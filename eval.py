"""
Standalone evaluation script.

Usage:
    python eval.py --data_path . --weights checkpoints/arch2/best_checkpoint.pth --arch 2
    python eval.py --data_path . --weights checkpoints/arch3/best_checkpoint.pth --arch 3
    python eval.py --data_path . --weights checkpoints/arch1/best_checkpoint.pth --arch 1
"""

import argparse
import torch
import torch.nn as nn
from torch.cuda.amp import autocast
from torch.utils.data import DataLoader

from dataset import EOSARDataset


def parse_args():
    p = argparse.ArgumentParser(description="EO-SAR Change Detection — Evaluation")
    p.add_argument("--data_path", required=True,
                   help="Dataset root (must contain val/val/ and test/test/)")
    p.add_argument("--weights", required=True,
                   help="Path to best_checkpoint.pth")
    p.add_argument("--arch", type=int, choices=[1, 2, 3], required=True,
                   help="Architecture number: 1, 2, or 3")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--splits", nargs="+", default=["val", "test"],
                   choices=["val", "test"], help="Splits to evaluate")
    return p.parse_args()


def load_model(arch, weights_path, device):
    if arch == 1:
        from model import build_model
        model = build_model()
    elif arch == 2:
        from model_arch2 import build_model_arch2
        model = build_model_arch2()
    else:
        from model_arch3 import build_model_arch3
        model = build_model_arch3()

    ckpt = torch.load(weights_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    print(f"Architecture {arch} loaded from {weights_path}")
    print(f"  Saved at epoch {ckpt['epoch'] + 1}  |  val_f1={ckpt['val_f1']:.4f}")
    if arch == 3:
        g_bn  = model.attn_bottleneck.gamma.item()
        g_mid = model.attn_mid.gamma.item()
        print(f"  Learned gamma — bottleneck: {g_bn:.4f}  mid-level: {g_mid:.4f}")
    return model, ckpt


@torch.no_grad()
def evaluate(model, loader, bce_fn, arch, device, amp=True):
    model.eval()
    total_loss = 0.0
    tp = fp = fn = 0.0

    for batch in loader:
        images = batch["image"].to(device)
        masks  = batch["mask"].to(device)

        with autocast(enabled=amp):
            if arch == 1:
                logits = model(images)
            else:
                eo  = images[:, :3]
                sar = images[:, 3:]
                logits = model(eo, sar)

            valid  = masks != 255
            pred_v = logits.squeeze(1)[valid]
            tgt_v  = masks[valid].float()

            if pred_v.numel() > 0:
                loss = bce_fn(pred_v, tgt_v)
                total_loss += loss.item()

        pred_bin = (torch.sigmoid(logits.squeeze(1)) > 0.5).long()
        valid_cpu = (masks != 255)
        p = pred_bin[valid_cpu]
        g = masks[valid_cpu]
        tp += ((p == 1) & (g == 1)).sum().item()
        fp += ((p == 1) & (g == 0)).sum().item()
        fn += ((p == 0) & (g == 1)).sum().item()

    eps = 1e-8
    return {
        "loss":      total_loss / max(len(loader), 1),
        "iou":       tp / (tp + fp + fn + eps),
        "f1":        2 * tp / (2 * tp + fp + fn + eps),
        "precision": tp / (tp + fp + eps),
        "recall":    tp / (tp + fn + eps),
    }


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp    = device == "cuda"
    print(f"Device : {device}")

    model, ckpt = load_model(args.arch, args.weights, device)

    pos_weight = ckpt.get("cfg", {}).get("pos_weight", 10.0)
    bce_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], device=device)
    )

    print(f"\n{'Split':<6}  {'IoU':>6}  {'F1':>6}  {'Precision':>10}  {'Recall':>7}  {'Loss':>7}")
    print("-" * 50)

    for split in args.splits:
        ds = EOSARDataset(split, root=args.data_path, augment=False)
        loader = DataLoader(ds, batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers,
                            pin_memory=(device == "cuda"))
        m = evaluate(model, loader, bce_fn, args.arch, device, amp)
        print(
            f"{split:<6}  {m['iou']:>6.4f}  {m['f1']:>6.4f}"
            f"  {m['precision']:>10.4f}  {m['recall']:>7.4f}  {m['loss']:>7.4f}"
        )


if __name__ == "__main__":
    main()
