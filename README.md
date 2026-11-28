# GridDehazeNet for NH-HAZE Non-Homogeneous Image Dehazing

Modernized PyTorch implementation of **GridDehazeNet** (*Liu et al., ICCV 2019*) adapted and extended for the **NH-HAZE** non-homogeneous dehazing benchmark (*Ancuti et al., CVPRW 2020*), engineered to run cleanly on an **NVIDIA RTX 3060 Ti (8GB VRAM)** workstation.

## Key Modernizations & Extensions

- **Modern PyTorch & Scikit-Image Compatibility**: Updated `torchvision.models.vgg16` to `VGG16_Weights.IMAGENET1K_V1` (with backward-compatible fallback), replaced deprecated `skimage.measure.compare_psnr`/`compare_ssim` with `skimage.metrics.peak_signal_noise_ratio` and `structural_similarity(channel_axis=2, data_range=1.0)`, and removed legacy multi-GPU `DataParallel` assumptions for single-GPU/CPU portability.
- **Automatic Mixed Precision (`--use_amp`)**: Supports `torch.amp.autocast` + `GradScaler` so `512x512` patch training fits comfortably inside 8GB VRAM.
- **Leak-Free NH-HAZE Split (`prepare_data.py`)**: Deterministic 45 / 5 / 5 split (`01–45` train, `46–50` val, `51–55` test) resized cleanly to `1600x1200` (4:3, Bicubic).
- **Modular Loss (`loss.py`)**:
  - `baseline`: `SmoothL1Loss` (`256x256` crops)
  - `modified`: `SmoothL1Loss + lambda_vgg * PerceptualLoss(VGG16) + lambda_ssim * (1 - MS-SSIM)` (`512x512` crops, defaults `lambda_vgg=0.04`, `lambda_ssim=0.5`)
- **Structured Logging & Publication Visuals (`train.py`, `evaluate.py`)**: Exports per-epoch CSV logs (`checkpoints/<exp_name>/training_log.csv`), test metrics (`results/metrics_summary.csv`), zoomed-inset comparison grids (`results/comparison_grid.png`, `results/comparisons/`), and training curves (`results/training_curves.png`).

---

## Repository Structure

```text
GridDehazeNet/
├── prepare_data.py          # NH-HAZE 45/5/5 split & 1600x1200 Bicubic preprocessing
├── train_data.py            # Training Dataset (configurable crop size, random H-flip)
├── val_data.py              # Validation/Test Dataset (dynamic paths, mod-16 padding)
├── model.py                 # GridDehazeNet architecture
├── residual_dense_block.py  # Residual Dense Block (RDB)
├── perceptual.py            # VGG-16 perceptual loss network
├── loss.py                  # Modular baseline & modified loss functions
├── utils.py                 # PSNR/SSIM metrics, AMP helpers, checkpoint utilities
├── train.py                 # Training pipeline with AMP and CSV logging
├── test.py                  # Standalone inference/testing script
├── evaluate.py              # Full test evaluation, zoom-inset grids & training curves
├── requirements.txt
└── environment.yml
```

---

## Step-by-Step Lab Execution Guide

### 1. Environment Installation (Lab PC)

#### Option A: Conda (Recommended)
```bash
git clone <YOUR_GITHUB_REPO_URL>
cd GridDehazeNet
conda env create -f environment.yml
conda activate griddehazenet-nhhaze
```

#### Option B: Python `venv` + `pip` (Python 3.10+)
```bash
git clone <YOUR_GITHUB_REPO_URL>
cd GridDehazeNet
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

pip install --upgrade pip
# Install PyTorch with CUDA 12.1 (adjust cu121/cu124 to match your NVIDIA driver)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Verify GPU visibility:
```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

---

### 2. Dataset Preparation (`prepare_data.py`)

Place the 55 raw NH-HAZE pairs (`01_hazy.png`, `01_GT.png`, ..., `55_hazy.png`, `55_GT.png`) inside `./raw_nh_haze/` (or pass `--raw_dir /path/to/NH-HAZE`), then run:

```bash
python prepare_data.py --raw_dir ./raw_nh_haze --output_dir ./data
```

This creates:
- `./data/train/{hazy,gt}/` (`01.png` – `45.png`) + `train_list.txt`
- `./data/val/{hazy,gt}/` (`46.png` – `50.png`) + `val_list.txt`
- `./data/test/{hazy,gt}/` (`51.png` – `55.png`) + `test_list.txt`

---

### 3. Experiment 1 — Baseline (`256x256`, `SmoothL1Loss`, 100 Epochs)

```bash
python train.py \
  --exp_mode baseline \
  --exp_name baseline \
  --crop_size 256 \
  --train_batch_size 8 \
  --epochs 100 \
  --learning_rate 1e-3 \
  --lr_step 20 \
  --lr_decay 0.5
```

Outputs saved to `checkpoints/baseline/`:
- `best_model.pth` (highest validation PSNR)
- `latest_checkpoint.pth` (for `--resume`)
- `training_log.csv` (`epoch,train_loss,val_psnr,val_ssim,lr,epoch_time_sec`)
- `config.json`

---

### 4. Experiment 2 — Modified (`512x512`, `SmoothL1 + VGG16 + MS-SSIM`, 100 Epochs, AMP Enabled)

```bash
python train.py \
  --exp_mode modified \
  --exp_name modified \
  --crop_size 512 \
  --train_batch_size 4 \
  --epochs 100 \
  --learning_rate 1e-3 \
  --lr_step 20 \
  --lr_decay 0.5 \
  --lambda_vgg 0.04 \
  --lambda_ssim 0.5 \
  --use_amp
```

> **RTX 3060 Ti (8GB VRAM) Note:** `--train_batch_size 4` with `--use_amp` keeps peak VRAM comfortably below 8GB at `512x512` resolution. Because NH-HAZE contains 45 training scenes, you can optionally pass `--repeat_factor 8` (360 crops/epoch) if you want more gradient updates per epoch.

---

### 5. Evaluation & Report Visualization (`evaluate.py`)

Run evaluation on `./data/test/` (`51.png` – `55.png`) comparing both trained models:

```bash
python evaluate.py \
  --test_dir ./data/test \
  --test_list ./data/test/test_list.txt \
  --baseline_ckpt ./checkpoints/baseline/best_model.pth \
  --modified_ckpt ./checkpoints/modified/best_model.pth \
  --baseline_log ./checkpoints/baseline/training_log.csv \
  --modified_log ./checkpoints/modified/training_log.csv \
  --output_dir ./results \
  --use_amp
```

Generated report assets in `./results/`:
- `results/metrics_summary.csv` — Per-image and mean PSNR/SSIM table (`Hazy`, `Baseline`, `Modified`, `Gain`)
- `results/comparison_grid.png` — Combined 5-scene visual grid with zoomed detail insets
- `results/comparisons/compare_51.png` … `compare_55.png` — High-resolution per-scene comparison figures
- `results/training_curves.png` — Training loss, validation PSNR, and validation SSIM curves
- `results/baseline/` & `results/modified/` — Dehazed test PNGs

---

## References

- **GridDehazeNet**: X. Liu, Y. Ma, Z. Shi, and J. Chen, *"GridDehazeNet: Attention-Based Multi-Scale Network for Image Dehazing,"* ICCV 2019.
- **NH-HAZE Dataset**: C. O. Ancuti, C. Ancuti, and R. Timofte, *"NH-HAZE: An Image Dehazing Benchmark with Non-Homogeneous Hazy and Haze-Free Images,"* CVPRW 2020.
