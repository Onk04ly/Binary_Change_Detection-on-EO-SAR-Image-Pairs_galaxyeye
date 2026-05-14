"""
Balanced batch sampler for EO-SAR change detection training.

EDA Check 2 revealed that only 713 of 2,781 training tiles contain any change
pixels. The remaining 2,068 are pure No-Change tiles. This means the effective
pixel-level imbalance is 1:109, not the naive 1:63 seen in per-pixel counts.

Strategy: guarantee exactly `pos_fraction` of every batch comes from the 713
change-positive tiles by using a two-stream batch sampler. Both streams are
reshuffled each epoch so the model sees all samples over time.
"""

import itertools
import random
from pathlib import Path

import numpy as np
import tifffile
import torch
from torch.utils.data import DataLoader, Sampler

from dataset import DATA_ROOTS, EOSARDataset

# ---------------------------------------------------------------------------
# Key constants — derived from EDA Check 2, do NOT change without re-running
# ---------------------------------------------------------------------------
N_TRAIN          = 2781
N_CHANGE_POS     = 713    # tiles with >= 1 change pixel
N_CHANGE_NEG     = 2068   # pure No-Change tiles
EFFECTIVE_RATIO  = 109    # effective pixel-level imbalance (pos_weight for BCE)


# ---------------------------------------------------------------------------
# Index builder — scans target masks once, caches result
# ---------------------------------------------------------------------------

def build_pos_neg_indices(root: str = ".") -> tuple[list[int], list[int]]:
    """
    Return (pos_indices, neg_indices) by scanning every training mask.
    Slow on first call (~2781 reads), but called once before training.
    """
    base = Path(root) / DATA_ROOTS["train"]
    tgt_files = sorted((base / "target").glob("*.tif"))

    pos, neg = [], []
    for i, tf in enumerate(tgt_files):
        raw = tifffile.imread(tf)
        has_change = bool(((raw == 2) | (raw == 3)).any())
        (pos if has_change else neg).append(i)

    assert len(pos) + len(neg) == len(tgt_files), "index count mismatch"
    return pos, neg


# ---------------------------------------------------------------------------
# Balanced batch sampler
# ---------------------------------------------------------------------------

class BalancedBatchSampler(Sampler):
    """
    Yields batches where exactly `ceil(batch_size * pos_fraction)` indices
    come from change-positive tiles and the rest from pure No-Change tiles.

    Both pools are reshuffled each epoch. Positives are cycled (oversampled)
    because there are far fewer of them. Negatives are sampled without
    replacement within an epoch; if the negative pool runs out mid-epoch it
    restarts automatically via itertools.cycle.

    Args:
        pos_indices:   list of dataset indices that contain change pixels
        neg_indices:   list of dataset indices with zero change pixels
        batch_size:    total samples per batch
        pos_fraction:  fraction of each batch from positive tiles (default 0.5)
        drop_last:     drop the final incomplete batch (default False)
    """

    def __init__(
        self,
        pos_indices: list[int],
        neg_indices: list[int],
        batch_size: int,
        pos_fraction: float = 0.5,
        drop_last: bool = False,
    ):
        super().__init__()
        self.pos        = list(pos_indices)
        self.neg        = list(neg_indices)
        self.batch_size = batch_size
        self.n_pos      = max(1, round(batch_size * pos_fraction))
        self.n_neg      = batch_size - self.n_pos
        self.drop_last  = drop_last

    def __len__(self) -> int:
        total = len(self.pos) + len(self.neg)
        if self.drop_last:
            return total // self.batch_size
        return (total + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        pos_shuffled = self.pos.copy()
        neg_shuffled = self.neg.copy()
        random.shuffle(pos_shuffled)
        random.shuffle(neg_shuffled)

        pos_pool = itertools.cycle(pos_shuffled)
        neg_pool = itertools.cycle(neg_shuffled)

        for _ in range(len(self)):
            batch = [next(pos_pool) for _ in range(self.n_pos)]
            batch += [next(neg_pool) for _ in range(self.n_neg)]
            random.shuffle(batch)
            yield batch


# ---------------------------------------------------------------------------
# Convenience: build train DataLoader with balanced sampler
# ---------------------------------------------------------------------------

def build_train_loader(
    root: str = ".",
    batch_size: int = 8,
    pos_fraction: float = 0.5,
    num_workers: int = 2,
    pin_memory: bool = True,
) -> DataLoader:
    """
    Returns a DataLoader whose batches always contain >= pos_fraction
    change-positive tiles.

    Example:
        loader = build_train_loader(root=".", batch_size=8, pos_fraction=0.5)
        for batch in loader:
            images = batch["image"]   # (8, 4, 1024, 1024)
            masks  = batch["mask"]    # (8, 1024, 1024)
    """
    dataset = EOSARDataset("train", root=root, augment=True)
    pos_idx, neg_idx = build_pos_neg_indices(root=root)

    sampler = BalancedBatchSampler(
        pos_indices=pos_idx,
        neg_indices=neg_idx,
        batch_size=batch_size,
        pos_fraction=pos_fraction,
    )

    return DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Building pos/neg index split ...")
    pos_idx, neg_idx = build_pos_neg_indices(root=".")
    print(f"  Change-positive tiles : {len(pos_idx):,}  (expected 713)")
    print(f"  Pure No-Change tiles  : {len(neg_idx):,}  (expected 2068)")

    BATCH = 8
    sampler = BalancedBatchSampler(pos_idx, neg_idx, batch_size=BATCH, pos_fraction=0.5)
    print(f"\nSampler: {len(sampler)} batches/epoch, {BATCH} samples/batch")
    print(f"  Pos per batch : {sampler.n_pos}  ({100*sampler.n_pos/BATCH:.0f}%)")
    print(f"  Neg per batch : {sampler.n_neg}  ({100*sampler.n_neg/BATCH:.0f}%)")

    # Check first 5 batches — count how many indices are from pos set
    pos_set = set(pos_idx)
    it = iter(sampler)
    for b in range(5):
        batch_indices = next(it)
        n_pos_in_batch = sum(1 for i in batch_indices if i in pos_set)
        print(f"  Batch {b+1}: {n_pos_in_batch}/{BATCH} from positive tiles")
