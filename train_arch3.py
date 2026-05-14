"""
EO-SAR Change Detection — Architecture 3 Training Script

Changes from train_arch2.py:
  - Model       : DualEncoderAttentionUNet from model_arch3
  - batch_size  : 6 (attention adds bottleneck tensors; AMP fits T4 at 512×512)
  - grad_accum  : 2 steps → effective batch size 12 (same as Arch 2 effective BS)
  - num_epochs  : 35  (attention params slow convergence slightly)
  - patience    : 6
  - scheduler   : CosineAnnealingLR with eta_min=1e-6 (prevents late-epoch oscillation)
  - LR groups   : EO encoder 3e-5 | SAR encoder 3e-4 | decoder+attention 3e-4
  - checkpoint  : checkpoints/arch3/  (never overwrites Arch 1 or Arch 2)
  - forward     : identical to Arch 2 — model(image[:,:3], image[:,3:])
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
from model_arch3 import build_model_arch3
from sampler import BalancedBatchSampler, build_pos_neg_indices

# ============================================================================
# SECTION 1 — Configuration
# ============================================================================

CFG = {
    # Data
    "root":                ".",
    "crop_size":           512,
    "num_workers":         2,
    # Training
    "batch_size":          6,        # attention adds VRAM; 6 fits T4 at 512×512 + AMP
    "grad_accum_steps":    2,        # effective batch size = 6 × 2 = 12
    "val_batch_size":      4,
    "num_epochs":          35,
    "lr":                  3e-4,     # SAR encoder + decoder + attention modules
    "lr_eo":               3e-5,     # EO encoder — pretrained, gentle fine-tune
    "pos_fraction":        0.5,
    "early_stop_patience": 6,
    "balanced_subset":     False,    # full 2,781 training tiles
    # Loss
    "pos_weight":          10.0,
    # Model
    "encoder":             "resnet50",
    # Checkpointing — override in kaggle runner before calling main()
    "checkpoint_dir":      "/content/drive/MyDrive/galaxyeye_checkpoints/arch3",
    "resume":              False,
    # Misc
    "seed":                42,
    "amp":                 True,
}

DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"
CKPT_DIR  = Path(CFG["checkpoint_dir"])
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
        random.seed(cfg["seed"])
        neg_idx = random.sample(neg_idx, len(pos_idx))
        print(f"Balanced subset: {len(pos_idx)} pos + {len(neg_idx)} neg = {len(pos_idx)+len(neg_idx)} tiles")
    else:
        print(f"Full dataset: {len(pos_idx)} pos + {len(neg_idx)} neg = {len(pos_idx)+len(neg_idx)} tiles")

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
    model = build_model_arch3(encoder_name=cfg["encoder"]).to(DEVICE)

    bce_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([cfg["pos_weight"]], device=DEVICE)
    )

    # Three explicit parameter groups:
    #   1. EO encoder      — pretrained ImageNet weights, gentle fine-tune
    #   2. SAR encoder     — weight-averaged init, learns from scratch
    #   3. Decoder + attn  — randomly initialized, full learning rate
    eo_param_ids  = {id(p) for p in model.eo_encoder.parameters()}
    sar_param_ids = {id(p) for p in model.sar_encoder.parameters()}

    eo_params   = list(model.eo_encoder.parameters())
    sar_params  = list(model.sar_encoder.parameters())
    rest_params = [
        p for p in model.parameters()
        if id(p) not in eo_param_ids and id(p) not in sar_param_ids
    ]

    optimizer = torch.optim.AdamW([
        {"params": eo_params,   "lr": cfg["lr_eo"]},   # 3e-5
        {"params": sar_params,  "lr": cfg["lr"]},       # 3e-4
        {"params": rest_params, "lr": cfg["lr"]},       # 3e-4
    ])

    # eta_min=1e-6: decays to near-zero by final epoch; prevents late oscillation
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["num_epochs"], eta_min=1e-6
    )
    scaler = GradScaler(enabled=cfg["amp"])

    return model, bce_fn, optimizer, scheduler, scaler


# ============================================================================
# Helpers — crop, loss, metrics (identical to Arch 2)
# ============================================================================

def _random_crop(
    image: torch.Tensor,
    mask:  torch.Tensor,
    size:  int,
) -> tuple[torch.Tensor, torch.Tensor]:
    _, H, W = image.shape
    top  = random.randint(0, H - size)
    left = random.randint(0, W - size)
    return image[:, top:top+size, left:left+size], mask[top:top+size, left:left+size]


def _compute_loss(
    logits: torch.Tensor,
    mask:   torch.Tensor,
    bce_fn,
) -> torch.Tensor:
    valid  = mask != 255
    pred_v = logits.squeeze(1)[valid]
    tgt_v  = mask[valid].float()

    if pred_v.numel() == 0:
        return logits.sum() * 0.0

    bce   = bce_fn(pred_v, tgt_v)
    prob  = torch.sigmoid(pred_v)
    inter = (prob * tgt_v).sum()
    dice  = 1.0 - (2.0 * inter + 1.0) / (prob.sum() + tgt_v.sum() + 1.0)
    return 0.5 * bce + 0.5 * dice


@torch.no_grad()
def _accumulate_metrics(
    logits: torch.Tensor,
    mask:   torch.Tensor,
    tp: float, fp: float, fn: float,
) -> tuple[float, float, float]:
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
    total_loss  = 0.0
    size        = cfg["crop_size"]
    accum_steps = cfg.get("grad_accum_steps", 1)

    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(loader):
        images = batch["image"]
        masks  = batch["mask"]

        cropped_imgs, cropped_msks = [], []
        for img, msk in zip(images, masks):
            ci, cm = _random_crop(img, msk, size)
            cropped_imgs.append(ci)
            cropped_msks.append(cm)
        images = torch.stack(cropped_imgs).to(DEVICE)
        masks  = torch.stack(cropped_msks).to(DEVICE)

        eo  = images[:, :3, :, :]
        sar = images[:, 3:, :, :]

        with autocast(enabled=cfg["amp"]):
            logits = model(eo, sar)
            loss   = _compute_loss(logits, masks, bce_fn) / accum_steps

        scaler.scale(loss).backward()

        if (step + 1) % accum_steps == 0 or (step + 1) == len(loader):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item() * accum_steps

    return total_loss / len(loader)


# ============================================================================
# SECTION 5 — Validation / evaluation block
# ============================================================================

@torch.no_grad()
def evaluate(model, loader, bce_fn, cfg: dict) -> dict:
    model.eval()
    total_loss = 0.0
    tp = fp = fn = 0.0

    for batch in loader:
        images = batch["image"].to(DEVICE)
        masks  = batch["mask"].to(DEVICE)

        eo  = images[:, :3, :, :]
        sar = images[:, 3:, :, :]

        with autocast(enabled=cfg["amp"]):
            logits = model(eo, sar)
            loss   = _compute_loss(logits, masks, bce_fn)

        total_loss += loss.item()
        tp, fp, fn = _accumulate_metrics(logits, masks, tp, fp, fn)

    metrics         = _final_metrics(tp, fp, fn)
    metrics["loss"] = total_loss / len(loader)
    return metrics


# ============================================================================
# Main
# ============================================================================

def main():
    global CKPT_DIR, BEST_CKPT, LAST_CKPT

    CKPT_DIR  = Path(CFG["checkpoint_dir"])
    BEST_CKPT = CKPT_DIR / "best_checkpoint.pth"
    LAST_CKPT = CKPT_DIR / "last_checkpoint.pth"
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    set_seed(CFG["seed"])

    eff_bs = CFG["batch_size"] * CFG.get("grad_accum_steps", 1)
    print(f"Device         : {DEVICE}")
    print(f"AMP            : {CFG['amp']}")
    print(f"Epochs         : {CFG['num_epochs']}  |  BS: {CFG['batch_size']}  |  Eff BS: {eff_bs}  |  Crop: {CFG['crop_size']}")
    print(f"LR (EO enc)    : {CFG['lr_eo']}  |  LR (SAR enc + decoder + attn): {CFG['lr']}")
    print(f"Checkpoints    : {CKPT_DIR}")

    print("\nBuilding index of change-positive tiles ...")
    train_loader, val_loader, test_loader = build_loaders(CFG)

    model, bce_fn, optimizer, scheduler, scaler = build_components(CFG)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters     : {n_params / 1e6:.1f}M  (expect 48–63 M)")

    # Verify gamma=0 at init before training starts
    g_bn  = model.attn_bottleneck.gamma.item()
    g_mid = model.attn_mid.gamma.item()
    assert g_bn == 0.0 and g_mid == 0.0, \
        f"gamma not zero at init (bn={g_bn}, mid={g_mid}) — abort"
    print(f"Attention gamma check: bottleneck={g_bn:.1f}  mid={g_mid:.1f}  OK")

    start_epoch      = 0
    best_f1          = 0.0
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
            "epoch":            epoch,
            "model":            model.state_dict(),
            "optimizer":        optimizer.state_dict(),
            "scheduler":        scheduler.state_dict(),
            "scaler":           scaler.state_dict(),
            "best_f1":          best_f1,
            "val_f1":           val_m["f1"],
            "val_iou":          val_m["iou"],
            "patience_counter": patience_counter,
            "cfg":              CFG,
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
