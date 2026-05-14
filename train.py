"""
EO-SAR Change Detection — Training Script

Sections:
  1. Configuration        — all hyperparameters in one place
  2. DataLoaders          — train (balanced sampler) + val/test (sequential)
  3. Model / loss / opt   — UNet, BCE+Dice, AdamW, CosineAnnealingLR, AMP scaler
  4. Training loop        — random 512x512 crop, AMP forward/backward, checkpointing
  5. Evaluation block     — IoU, F1, Precision, Recall on Change class only

Key constraints carried from EDA (do NOT change without re-running EDA):
  - pos_weight = 10 (not 109; sampler absorbs the rest of the imbalance)
  - ignore_index = 255 — loss manually skips these pixels
  - Metrics on Change class only; accuracy is meaningless at 1:109 imbalance
"""

import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from dataset import EOSARDataset
from model import build_model
from sampler import BalancedBatchSampler, build_pos_neg_indices

# ============================================================================
# SECTION 1 — Configuration
# ============================================================================

CFG = {
    # Data
    "root":            ".",
    "crop_size":       256,      # 512→256 cuts memory/compute 4x; still meaningful context
    "num_workers":     2,
    # Training  (Architecture 1 baseline — tuned for single T4, ~1–1.5 hrs total)
    "batch_size":      16,       # doubled; fits T4 at 256x256 with AMP
    "val_batch_size":  4,
    "num_epochs":      15,       # baseline needs to show failure mode, not full convergence
    "lr":              3e-4,
    "pos_fraction":    0.5,      # fraction of each train batch from change-positive tiles
    "early_stop_patience": 4,    # stop if val F1 doesn't improve for 4 consecutive epochs
    "balanced_subset": True,     # 713 pos + 713 neg only — halves batches/epoch
    # Loss
    "pos_weight":      10.0,     # BCE pos_weight; sampler handles remaining imbalance
    # Model
    "encoder":         "resnet34",   # faster than resnet50; fine for baseline
    "encoder_weights": "imagenet",
    # Checkpointing — override in colab_runner before calling main()
    "checkpoint_dir":  "/content/drive/MyDrive/galaxyeye_checkpoints",
    "resume":          False,    # set True to continue from last_checkpoint.pth
    # Misc
    "seed":            42,
    "amp":             True,     # Automatic Mixed Precision (mandatory on Colab)
}

DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"
CKPT_DIR = Path(CFG["checkpoint_dir"])
BEST_CKPT = CKPT_DIR / "best_checkpoint.pth"
LAST_CKPT = CKPT_DIR / "last_checkpoint.pth"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================================
# SECTION 2 — DataLoaders
# ============================================================================

def build_loaders(cfg: dict):
    train_ds = EOSARDataset("train", root=cfg["root"], augment=True)
    val_ds   = EOSARDataset("val",   root=cfg["root"], augment=False)
    test_ds  = EOSARDataset("test",  root=cfg["root"], augment=False)

    pos_idx, neg_idx = build_pos_neg_indices(root=cfg["root"])

    if cfg.get("balanced_subset", False):
        # Architecture 1 baseline: all 713 pos + 713 randomly sampled neg
        random.seed(cfg["seed"])
        neg_idx = random.sample(neg_idx, len(pos_idx))
        print(f"Balanced subset: {len(pos_idx)} pos + {len(neg_idx)} neg = {len(pos_idx)+len(neg_idx)} tiles")

    sampler = BalancedBatchSampler(
        pos_indices=pos_idx,
        neg_indices=neg_idx,
        batch_size=cfg["batch_size"],
        pos_fraction=cfg["pos_fraction"],
    )

    train_loader = DataLoader(
        train_ds,
        batch_sampler=sampler,
        num_workers=cfg["num_workers"],
        pin_memory=(DEVICE == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["val_batch_size"],
        shuffle=False,
        num_workers=cfg["num_workers"],
        pin_memory=(DEVICE == "cuda"),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg["val_batch_size"],
        shuffle=False,
        num_workers=cfg["num_workers"],
        pin_memory=(DEVICE == "cuda"),
    )
    return train_loader, val_loader, test_loader


# ============================================================================
# SECTION 3 — Model / Loss / Optimizer
# ============================================================================

def build_components(cfg: dict):
    model = build_model(
        encoder_name=cfg["encoder"],
        encoder_weights=cfg["encoder_weights"],
    ).to(DEVICE)

    bce_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([cfg["pos_weight"]], device=DEVICE)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["num_epochs"]
    )
    scaler = GradScaler(enabled=cfg["amp"])

    return model, bce_fn, optimizer, scheduler, scaler


# ============================================================================
# Helpers — crop, loss, metrics
# ============================================================================

def _random_crop(
    image: torch.Tensor,    # (4, H, W)
    mask:  torch.Tensor,    # (H, W)
    size:  int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the same random crop to image and mask so they stay aligned."""
    _, H, W = image.shape
    top  = random.randint(0, H - size)
    left = random.randint(0, W - size)
    return image[:, top:top+size, left:left+size], mask[top:top+size, left:left+size]


def _compute_loss(
    logits: torch.Tensor,   # (B, 1, H, W)
    mask:   torch.Tensor,   # (B, H, W)  values: {0, 1, 255}
    bce_fn,
) -> torch.Tensor:
    """
    Combined BCE + Dice loss with manual ignore_index=255 handling.

    Pixels where mask == 255 are excluded from both BCE and Dice.
    This is not automatic — we build a valid boolean mask and index into it.
    """
    valid  = mask != 255                        # (B, H, W) bool
    pred_v = logits.squeeze(1)[valid]           # (N,) logits
    tgt_v  = mask[valid].float()               # (N,) 0.0 or 1.0

    if pred_v.numel() == 0:
        return logits.sum() * 0.0              # differentiable zero, no valid px

    bce  = bce_fn(pred_v, tgt_v)

    prob  = torch.sigmoid(pred_v)
    inter = (prob * tgt_v).sum()
    dice  = 1.0 - (2.0 * inter + 1.0) / (prob.sum() + tgt_v.sum() + 1.0)

    return 0.5 * bce + 0.5 * dice


@torch.no_grad()
def _accumulate_metrics(
    logits: torch.Tensor,   # (B, 1, H, W)
    mask:   torch.Tensor,   # (B, H, W)
    tp: float, fp: float, fn: float,
) -> tuple[float, float, float]:
    """Accumulate TP/FP/FN for the Change class (label=1), ignoring mask==255."""
    valid    = mask != 255
    pred_bin = (torch.sigmoid(logits.squeeze(1)) > 0.5).long()
    pred_v   = pred_bin[valid]
    tgt_v    = mask[valid]

    tp += ((pred_v == 1) & (tgt_v == 1)).sum().item()
    fp += ((pred_v == 1) & (tgt_v == 0)).sum().item()
    fn += ((pred_v == 0) & (tgt_v == 1)).sum().item()
    return tp, fp, fn


def _final_metrics(tp: float, fp: float, fn: float) -> dict:
    eps = 1e-8
    return {
        "precision": tp / (tp + fp + eps),
        "recall":    tp / (tp + fn + eps),
        "f1":        2 * tp / (2 * tp + fp + fn + eps),
        "iou":       tp / (tp + fp + fn + eps),
    }


# ============================================================================
# SECTION 4 — Training loop
# ============================================================================

def train_one_epoch(model, loader, bce_fn, optimizer, scaler, cfg: dict) -> float:
    model.train()
    total_loss = 0.0
    size = cfg["crop_size"]

    for batch in loader:
        images = batch["image"]     # (B, 4, 1024, 1024) — full tiles from dataset
        masks  = batch["mask"]      # (B, 1024, 1024)

        # Apply random crop per sample; image and mask get same crop window
        cropped_imgs, cropped_msks = [], []
        for img, msk in zip(images, masks):
            ci, cm = _random_crop(img, msk, size)
            cropped_imgs.append(ci)
            cropped_msks.append(cm)
        images = torch.stack(cropped_imgs).to(DEVICE)   # (B, 4, crop, crop)
        masks  = torch.stack(cropped_msks).to(DEVICE)   # (B, crop, crop)

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=cfg["amp"]):
            logits = model(images)                      # (B, 1, crop, crop)
            loss   = _compute_loss(logits, masks, bce_fn)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

    return total_loss / len(loader)


# ============================================================================
# SECTION 5 — Validation / evaluation block
# ============================================================================

@torch.no_grad()
def evaluate(model, loader, bce_fn, cfg: dict) -> dict:
    """
    Run inference on loader, return loss + IoU/F1/Precision/Recall on Change class.
    Uses full tiles (no cropping) so metrics reflect real tile-level coverage.
    """
    model.eval()
    total_loss = 0.0
    tp = fp = fn = 0.0

    for batch in loader:
        images = batch["image"].to(DEVICE)
        masks  = batch["mask"].to(DEVICE)

        with autocast(enabled=cfg["amp"]):
            logits = model(images)
            loss   = _compute_loss(logits, masks, bce_fn)

        total_loss += loss.item()
        tp, fp, fn = _accumulate_metrics(logits, masks, tp, fp, fn)

    metrics        = _final_metrics(tp, fp, fn)
    metrics["loss"] = total_loss / len(loader)
    return metrics


# ============================================================================
# Main
# ============================================================================

def main():
    global CKPT_DIR, BEST_CKPT, LAST_CKPT

    # Re-resolve checkpoint paths in case CFG was patched externally
    CKPT_DIR  = Path(CFG["checkpoint_dir"])
    BEST_CKPT = CKPT_DIR / "best_checkpoint.pth"
    LAST_CKPT = CKPT_DIR / "last_checkpoint.pth"
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    set_seed(CFG["seed"])

    print(f"Device     : {DEVICE}")
    print(f"AMP        : {CFG['amp']}")
    print(f"Epochs     : {CFG['num_epochs']}  |  BS: {CFG['batch_size']}  |  Crop: {CFG['crop_size']}")
    print(f"Checkpoints: {CKPT_DIR}")

    print("\nBuilding index of change-positive tiles ...")
    train_loader, val_loader, test_loader = build_loaders(CFG)

    model, bce_fn, optimizer, scheduler, scaler = build_components(CFG)

    start_epoch     = 0
    best_f1         = 0.0
    patience_counter = 0

    if CFG["resume"] and LAST_CKPT.exists():
        ckpt = torch.load(LAST_CKPT, map_location=DEVICE)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch      = ckpt["epoch"] + 1
        best_f1          = ckpt.get("best_f1", 0.0)
        patience_counter = ckpt.get("patience_counter", 0)
        print(f"Resumed from epoch {ckpt['epoch'] + 1}  |  best_f1={best_f1:.4f}")

    print(f"\n{'Ep':>3}  {'TrainLoss':>9}  {'ValLoss':>7}  {'IoU':>6}  {'F1':>6}  {'Time':>5}")
    print("-" * 48)

    for epoch in range(start_epoch, CFG["num_epochs"]):
        t0 = time.time()

        train_loss = train_one_epoch(model, train_loader, bce_fn, optimizer, scaler, CFG)
        val_m      = evaluate(model, val_loader, bce_fn, CFG)

        scheduler.step()
        elapsed = time.time() - t0

        print(
            f"{epoch+1:>3}  {train_loss:>9.4f}  {val_m['loss']:>7.4f}"
            f"  {val_m['iou']:>6.4f}  {val_m['f1']:>6.4f}  {elapsed:>4.0f}s"
        )

        state = {
            "epoch":           epoch,
            "model":           model.state_dict(),
            "optimizer":       optimizer.state_dict(),
            "scheduler":       scheduler.state_dict(),
            "scaler":          scaler.state_dict(),
            "best_f1":         best_f1,
            "val_f1":          val_m["f1"],
            "val_iou":         val_m["iou"],
            "patience_counter": patience_counter,
            "cfg":             CFG,
        }
        torch.save(state, LAST_CKPT)

        if val_m["f1"] > best_f1:
            best_f1          = val_m["f1"]
            patience_counter = 0
            state["best_f1"] = best_f1
            torch.save(state, BEST_CKPT)
            print(f"     -> Best model saved  val_f1={best_f1:.4f}")
        else:
            patience_counter += 1
            print(f"     -> No improvement  patience {patience_counter}/{CFG['early_stop_patience']}")
            if patience_counter >= CFG["early_stop_patience"]:
                print(f"Early stopping triggered at epoch {epoch + 1}.")
                break

    # Final evaluation on val + test with best checkpoint
    print("\n=== Final Evaluation (best checkpoint) ===")
    ckpt = torch.load(BEST_CKPT, map_location=DEVICE)
    model.load_state_dict(ckpt["model"])
    print(f"Loaded epoch {ckpt['epoch'] + 1}  |  saved val_f1={ckpt['val_f1']:.4f}\n")

    for split_name, loader in [("Val", val_loader), ("Test", test_loader)]:
        m = evaluate(model, loader, bce_fn, CFG)
        print(f"{split_name}:")
        print(f"  IoU       : {m['iou']:.4f}")
        print(f"  F1        : {m['f1']:.4f}")
        print(f"  Precision : {m['precision']:.4f}")
        print(f"  Recall    : {m['recall']:.4f}")
        print(f"  Loss      : {m['loss']:.4f}")
        print()


if __name__ == "__main__":
    main()
