"""
EO-SAR Change Detection Dataset
--------------------------------
Handles: loading, label remapping, per-modality normalisation, no-data masking.
"""

import random
from pathlib import Path

import numpy as np
import tifffile
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DATA_ROOTS = {
    "train": Path("train/train"),
    "val":   Path("val/val"),
    "test":  Path("test/test"),
}

# ImageNet stats (EO RGB, float [0,1])
EO_MEAN = [0.485, 0.456, 0.406]
EO_STD  = [0.229, 0.224, 0.225]

# SAR stats computed from 100 train samples, non-zero pixels only, float [0,1]
# Run compute_sar_stats() to recompute if dataset changes.
SAR_MEAN = [0.257015]
SAR_STD  = [0.165601]

IGNORE_INDEX = 255


# ---------------------------------------------------------------------------
# Label remapping
# ---------------------------------------------------------------------------

def remap_mask(mask: np.ndarray) -> np.ndarray:
    """Map {0,1} -> 0 (No-Change), {2,3} -> 1 (Change)."""
    out = np.zeros_like(mask, dtype=np.uint8)
    out[mask == 2] = 1
    out[mask == 3] = 1
    return out


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class EOSARDataset(Dataset):
    """
    Returns a dict with keys:
        image  : FloatTensor (4, H, W)  — 3ch EO + 1ch SAR, normalised
        mask   : LongTensor  (H, W)     — {0, 1, 255}; 255 = ignore
        name   : str                    — stem of the file
    """

    def __init__(
        self,
        split: str,
        root: str = ".",
        augment: bool = False,
        eo_mean=EO_MEAN,
        eo_std=EO_STD,
        sar_mean=SAR_MEAN,
        sar_std=SAR_STD,
    ):
        assert split in DATA_ROOTS, f"split must be one of {list(DATA_ROOTS)}"
        base = Path(root) / DATA_ROOTS[split]

        self.pre_files  = sorted((base / "pre-event").glob("*.tif"))
        self.post_files = sorted((base / "post-event").glob("*.tif"))
        self.tgt_files  = sorted((base / "target").glob("*.tif"))

        assert len(self.pre_files) == len(self.post_files) == len(self.tgt_files), \
            f"File count mismatch in split '{split}'"

        self.augment  = augment
        self.eo_mean  = torch.tensor(eo_mean,  dtype=torch.float32).view(-1, 1, 1)
        self.eo_std   = torch.tensor(eo_std,   dtype=torch.float32).view(-1, 1, 1)
        self.sar_mean = torch.tensor(sar_mean, dtype=torch.float32).view(-1, 1, 1)
        self.sar_std  = torch.tensor(sar_std,  dtype=torch.float32).view(-1, 1, 1)

    def __len__(self) -> int:
        return len(self.pre_files)

    def __getitem__(self, idx: int) -> dict:
        # ------------------------------------------------------------------ #
        # 1. Load raw arrays                                                  #
        # ------------------------------------------------------------------ #
        pre_raw  = tifffile.imread(self.pre_files[idx])   # (H, W, 3) uint8
        post_raw = tifffile.imread(self.post_files[idx])  # (H, W)    uint8
        tgt_raw  = tifffile.imread(self.tgt_files[idx])   # (H, W)    uint8

        # ------------------------------------------------------------------ #
        # 2. Label remapping {0,1}->0, {2,3}->1                              #
        # ------------------------------------------------------------------ #
        mask = remap_mask(tgt_raw).astype(np.int64)       # (H, W) values {0,1}

        # ------------------------------------------------------------------ #
        # 3. No-data mask                                                     #
        #    Pixel is no-data when EO is all-zero AND SAR is zero.           #
        #    These are cloud/tile-boundary artefacts — skip in loss.         #
        # ------------------------------------------------------------------ #
        eo_nodata  = (pre_raw == 0).all(axis=-1)          # (H, W) bool
        sar_nodata = (post_raw == 0)                       # (H, W) bool
        nodata     = eo_nodata & sar_nodata                # (H, W) bool
        mask[nodata] = IGNORE_INDEX                        # 255 skipped by loss

        # ------------------------------------------------------------------ #
        # 4. To float [0, 1]                                                  #
        # ------------------------------------------------------------------ #
        eo  = pre_raw.astype(np.float32)  / 255.0         # (H, W, 3)
        sar = post_raw.astype(np.float32) / 255.0         # (H, W)

        # ------------------------------------------------------------------ #
        # 5. To tensors  (C, H, W)                                           #
        # ------------------------------------------------------------------ #
        eo  = torch.from_numpy(eo).permute(2, 0, 1)       # (3, H, W)
        sar = torch.from_numpy(sar).unsqueeze(0)           # (1, H, W)

        # ------------------------------------------------------------------ #
        # 6. Per-modality normalisation                                       #
        #    EO  : ImageNet mean/std (standard for pretrained encoders)      #
        #    SAR : dataset-specific stats, computed excluding zero pixels    #
        # ------------------------------------------------------------------ #
        eo  = (eo  - self.eo_mean)  / self.eo_std
        sar = (sar - self.sar_mean) / self.sar_std

        # ------------------------------------------------------------------ #
        # 7. Concatenate into 4-channel input tensor                         #
        # ------------------------------------------------------------------ #
        image = torch.cat([eo, sar], dim=0)                # (4, H, W)

        # ------------------------------------------------------------------ #
        # 8. Optional augmentation (train only)                              #
        #    Geometric only — no colour jitter on SAR                       #
        # ------------------------------------------------------------------ #
        if self.augment:
            image, mask = _augment(image, mask)

        return {
            "image": image,                                          # (4, H, W) float32
            "mask":  torch.from_numpy(mask).long(),                  # (H, W)    int64
            "name":  self.pre_files[idx].stem,
        }


# ---------------------------------------------------------------------------
# Augmentation (geometric only)
# ---------------------------------------------------------------------------

def _augment(
    image: torch.Tensor,   # (4, H, W)
    mask:  np.ndarray,     # (H, W)
):
    mask_t = torch.from_numpy(mask).unsqueeze(0).long()    # (1, H, W)

    # Random horizontal flip
    if random.random() > 0.5:
        image  = TF.hflip(image)
        mask_t = TF.hflip(mask_t)

    # Random vertical flip
    if random.random() > 0.5:
        image  = TF.vflip(image)
        mask_t = TF.vflip(mask_t)

    # Random 90-degree rotation
    k = random.choice([0, 1, 2, 3])
    if k > 0:
        image  = torch.rot90(image,  k, dims=[1, 2])
        mask_t = torch.rot90(mask_t, k, dims=[1, 2])

    return image, mask_t.squeeze(0).numpy()


# ---------------------------------------------------------------------------
# Utility: recompute SAR stats (run once if dataset changes)
# ---------------------------------------------------------------------------

def compute_sar_stats(root: str = ".", n_samples: int = 100, seed: int = 42) -> tuple:
    """
    Compute SAR mean and std from non-zero pixels in train split.
    Returns (mean, std) as floats in [0, 1] range.
    """
    random.seed(seed)
    post_files = sorted((Path(root) / DATA_ROOTS["train"] / "post-event").glob("*.tif"))
    sample = random.sample(post_files, min(n_samples, len(post_files)))

    pixels = []
    for f in sample:
        img = tifffile.imread(f).astype(np.float32).ravel() / 255.0
        pixels.append(img[img > 0])

    all_px = np.concatenate(pixels)
    mean = float(all_px.mean())
    std  = float(all_px.std())
    print(f"SAR mean: {mean:.6f}  std: {std:.6f}  (from {len(all_px):,} non-zero pixels)")
    return mean, std


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ds = EOSARDataset("train", root=".", augment=True)
    print(f"Train samples: {len(ds)}")

    sample = ds[0]
    print(f"image shape : {sample['image'].shape}")   # expect (4, 1024, 1024)
    print(f"mask shape  : {sample['mask'].shape}")    # expect (1024, 1024)
    print(f"image dtype : {sample['image'].dtype}")
    print(f"mask unique : {sample['mask'].unique()}")
    print(f"name        : {sample['name']}")

    ignore_count = (sample['mask'] == 255).sum().item()
    change_count = (sample['mask'] == 1).sum().item()
    total        = sample['mask'].numel()
    print(f"ignore px   : {ignore_count:,} ({100*ignore_count/total:.2f}%)")
    print(f"change px   : {change_count:,} ({100*change_count/total:.2f}%)")
