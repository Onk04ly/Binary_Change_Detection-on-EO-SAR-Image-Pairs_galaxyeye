# EO-SAR Binary Change Detection
**GalaxEye Space — Technical Assignment**

---

## Project Description

Pixel-level binary change detection from co-registered pre/post-event EO-SAR image pairs.
Given a pre-event RGB optical image and a post-event SAR image of the same 1024×1024 tile,
the model predicts a binary mask identifying pixels where significant change (damage or
destruction) occurred.

**Approach:** Three progressively more capable architectures are developed and compared:

- **Architecture 1** — Single-encoder UNet: 4-channel (EO+SAR concatenated) input to a
  ResNet-50 encoder with a UNet decoder. Baseline.
- **Architecture 2** — Dual-encoder fusion UNet: Two independent ResNet-50 encoders
  (EO 3ch ImageNet-pretrained, SAR 1ch weight-averaged init) with concatenated skip
  connections at every decoder scale.
- **Architecture 3** — Dual-encoder + cross-modal attention: Extends Architecture 2 with
  lightweight `CrossModalAttention` gates at the bottleneck and mid-level scale. A
  learnable scalar `gamma` (init=0) ensures the module starts as pure concatenation and
  gradually learns cross-modal weighting.

**Key design choices driven by EDA:**
- Effective class imbalance is 1:109 (not 1:63) once 2,068 pure no-change tiles are
  accounted for → `BalancedBatchSampler` guarantees 50% change-positive tiles per batch
- Combined loss: 0.5 × BCEWithLogitsLoss(pos_weight=10) + 0.5 × Dice
- Per-modality normalisation: ImageNet stats for EO; dataset-specific stats for SAR
- Ignore index 255 masks no-data pixels (both EO and SAR all-zero) from loss

---

## Requirements

- Python 3.10 or higher
- CUDA-capable GPU (training; 16 GB VRAM recommended for Architecture 2 and 3)

All dependencies with pinned versions are listed in `requirements.txt`:

```
numpy==2.4.4
matplotlib==3.10.9
pillow==12.2.0
tifffile==2026.5.2
rasterio==1.5.0
jupyter==1.1.1
torch==2.11.0+cpu
torchvision==0.26.0+cpu
segmentation-models-pytorch>=0.3.4
```

> **Note:** `requirements.txt` pins the CPU-only torch build used for EDA.
> For GPU training install the CUDA build separately (see Environment Setup below).

---

## Environment Setup

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

# 2. Create and activate a virtual environment
python -m venv myenv

# Windows
myenv\Scripts\activate

# Linux / macOS
source myenv/bin/activate

# 3. Install EDA dependencies
pip install -r requirements.txt

# 4. Install GPU training dependencies (skip if running on Kaggle)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install segmentation-models-pytorch tifffile rasterio
```

---

## Dataset Structure

Place the dataset so the directory layout matches exactly:

```
<repo-root>/
├── train/
│   └── train/
│       ├── pre-event/     ← pre-event EO images  (.tif)
│       ├── post-event/    ← post-event SAR images (.tif)
│       └── target/        ← annotation masks      (.tif)
├── val/
│   └── val/
│       ├── pre-event/
│       ├── post-event/
│       └── target/
└── test/
    └── test/
        ├── pre-event/
        ├── post-event/
        └── target/
```

> The double-nested structure (`train/train/`, `val/val/`, `test/test/`) is required —
> `dataset.py` expects this layout.

**Label remapping** (applied automatically in `dataset.py`):

| Raw value | Class | → | Binary |
|-----------|-------|---|--------|
| 0 | Background | → | 0 (No-Change) |
| 1 | Intact | → | 0 (No-Change) |
| 2 | Damaged | → | 1 (Change) |
| 3 | Destroyed | → | 1 (Change) |

---

## Training

Edit the `CFG` dictionary at the top of the relevant training script to set your
`root` (dataset path) and `checkpoint_dir` before running.

**Architecture 1 (baseline):**
```bash
python train.py
```

**Architecture 2 (dual-encoder fusion):**
```bash
python train_arch2.py
```

**Architecture 3 (dual-encoder + attention):**
```bash
python train_arch3.py
```

**Key CFG fields to edit before running:**

```python
CFG = {
    "root":           ".",        # path to dataset root
    "checkpoint_dir": "./checkpoints/arch2",  # where to save checkpoints
    "resume":         False,      # set True to resume from last_checkpoint.pth
}
```

Checkpoints are saved after every epoch (`last_checkpoint.pth`) and whenever
validation F1 improves (`best_checkpoint.pth`).

**Training on Kaggle (recommended — free T4 GPU):**
Use the provided Kaggle runner notebooks:

| Notebook | Architecture |
|----------|-------------|
| `kaggle_runner.ipynb` | Architecture 1 |
| `kaggle_runner_arch2.ipynb` | Architecture 2 |
| `kaggle_runner_arch3.ipynb` | Architecture 3 |

Upload the notebook and all `.py` files + dataset to Kaggle, set the dataset slug
in Cell 1, then run all cells. Checkpoints are saved to `/kaggle/working/checkpoints/`.

---

## Evaluation

Evaluation runs automatically at the end of each training script on both val and test splits.
To evaluate from a saved checkpoint independently:

```bash
# Architecture 1
python eval.py --data_path . --weights checkpoints/arch1/best_checkpoint.pth --arch 1

# Architecture 2
python eval.py --data_path . --weights checkpoints/arch2/best_checkpoint.pth --arch 2

# Architecture 3
python eval.py --data_path . --weights checkpoints/arch3/best_checkpoint.pth --arch 3

# Evaluate on val split only
python eval.py --data_path . --weights checkpoints/arch2/best_checkpoint.pth --arch 2 --splits val

# Optional flags
#   --batch_size   (default 4)
#   --num_workers  (default 2)
```

`eval.py` reads the architecture flag, loads the correct model class, restores weights,
and reports IoU, F1, Precision, and Recall on the requested splits.
Pixel accuracy is intentionally omitted — it is uninformative at 1:109 class imbalance.

---

## Model Weights

Final trained checkpoints for all three architectures:

| Architecture | Download |
|---|---|
| Architecture 1 — best_checkpoint.pth | *link to be added after training* |
| Architecture 2 — best_checkpoint.pth | *link to be added after training* |
| Architecture 3 — best_checkpoint.pth | *link to be added after training* |

> Checkpoints will be hosted on Google Drive / HuggingFace Hub once training completes.
> Update these links before submission.

---

## Results

> Training on Kaggle NVIDIA Tesla T4. All metrics computed on remapped binary masks
> ({0=No-Change, 1=Change}). Pixel accuracy is not reported — meaningless at 1:109 imbalance.

| Architecture | Val IoU | Val F1 | Val Precision | Val Recall | Test IoU | Test F1 | Test Precision | Test Recall |
|---|---|---|---|---|---|---|---|---|
| Arch 1 — Single-Encoder UNet | 0.1882 | 0.3168 | 0.2063 | 0.6821 | 0.0238 | 0.0465 | 0.0240 | 0.7237 |
| Arch 2 — Dual-Encoder Fusion | 0.3354 | 0.5023 | 0.3660 | 0.8001 | 0.0646 | 0.1214 | 0.0704 | 0.4410 |
| Arch 3 — Dual-Encoder + Attention | 0.4454 | 0.6163 | 0.5280 | 0.7401 | 0.0635 | 0.1194 | 0.1405 | 0.1038 |

*Fill in after training completes.*

---

## Citation / References

**Architecture:**
- Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional Networks for
  Biomedical Image Segmentation.* MICCAI 2015.
  https://arxiv.org/abs/1505.04597

- He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image
  Recognition.* CVPR 2016.
  https://arxiv.org/abs/1512.03385

**Loss function:**
- Milletari, F., Navab, N., & Ahmadi, S. A. (2016). *V-Net: Fully Convolutional Neural
  Networks for Volumetric Medical Image Segmentation* (Dice loss).
  https://arxiv.org/abs/1606.04797

**Codebase:**
- Yakubovskiy, P. (2019). *segmentation-models-pytorch.*
  https://github.com/qubvel/segmentation_models.pytorch

**EO-SAR fusion reference:**
- Benedetti, P., Ienco, D., Gaetano, R., Ose, K., Pensa, R. G., & Dupuy, S. (2018).
  *M3Fusion: A Deep Learning Architecture for Multiscale Multimodal Multitemporal
  Satellite Data Fusion.* IEEE Journal of Selected Topics in Applied Earth Observations.
  https://arxiv.org/abs/1803.01945
