"""
Evaluation and publication-ready visualization pipeline for GridDehazeNet on NH-HAZE.

Computes per-image and mean PSNR / SSIM across the test split for both `baseline`
and `modified` models, exports `results/metrics_summary.csv`, renders comparison
grids (`Hazy Input | Baseline | Modified | Ground Truth`) with zoomed-in detail
insets, and plots `results/training_curves.png`.
"""

import argparse
import csv
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torch.utils.data import DataLoader

from model import GridDehazeNet
from utils import autocast_context, load_checkpoint
from val_data import ValData


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Baseline vs Modified GridDehazeNet on NH-HAZE")
    parser.add_argument("--test_dir", type=str, default="./data/test", help="Test dataset directory")
    parser.add_argument("--test_list", type=str, default="./data/test/test_list.txt", help="Test image list path")
    parser.add_argument("--baseline_ckpt", type=str, default="./checkpoints/baseline/best_model.pth",
                        help="Path to baseline model checkpoint")
    parser.add_argument("--modified_ckpt", type=str, default="./checkpoints/modified/best_model.pth",
                        help="Path to modified model checkpoint")
    parser.add_argument("--baseline_log", type=str, default="./checkpoints/baseline/training_log.csv",
                        help="Path to baseline training_log.csv")
    parser.add_argument("--modified_log", type=str, default="./checkpoints/modified/training_log.csv",
                        help="Path to modified training_log.csv")
    parser.add_argument("--output_dir", type=str, default="./results", help="Output directory for results")
    parser.add_argument("--use_amp", action="store_true", help="Use AMP during test inference")
    parser.add_argument("--num_workers", type=int, default=2, help="DataLoader worker processes")

    # Model architecture parameters
    parser.add_argument("--network_height", type=int, default=3)
    parser.add_argument("--network_width", type=int, default=6)
    parser.add_argument("--num_dense_layer", type=int, default=4)
    parser.add_argument("--growth_rate", type=int, default=16)
    return parser.parse_args()


def _build_and_load_model(args: argparse.Namespace, ckpt_path: str, device: torch.device) -> nn.Module:
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: '{ckpt_path}'")

    net = GridDehazeNet(
        height=args.network_height,
        width=args.network_width,
        num_dense_layer=args.num_dense_layer,
        growth_rate=args.growth_rate,
    ).to(device)
    load_checkpoint(net, ckpt_path, device)
    net.eval()
    return net


def _tensor_to_np_rgb(tensor: torch.Tensor) -> np.ndarray:
    """Convert [1, 3, H, W] tensor in [0, 1] to [H, W, 3] float32 numpy array."""
    arr = torch.clamp(tensor.detach().float(), 0.0, 1.0).squeeze(0).permute(1, 2, 0).cpu().numpy()
    return arr.astype(np.float32)


def _save_np_png(img_np: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    uint8_img = np.clip(np.round(img_np * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(uint8_img).save(path, format="PNG")


def _select_detail_patch(gt_np: np.ndarray, patch_w: int = 240, patch_h: int = 180) -> Tuple[int, int, int, int]:
    """Automatically locate a high-texture region (avoiding image borders) for zoomed insets."""
    h, w, _ = gt_np.shape
    patch_w = min(patch_w, max(32, w // 3))
    patch_h = min(patch_h, max(32, h // 3))

    gray = cv2.cvtColor((np.clip(gt_np, 0.0, 1.0) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(grad_x, grad_y)

    margin_x = max(16, int(w * 0.08))
    margin_y = max(16, int(h * 0.08))
    step_x = max(16, patch_w // 4)
    step_y = max(16, patch_h // 4)

    best_score = -1.0
    best_box = (w // 2 - patch_w // 2, h // 2 - patch_h // 2, patch_w, patch_h)

    for y in range(margin_y, max(margin_y + 1, h - margin_y - patch_h), step_y):
        for x in range(margin_x, max(margin_x + 1, w - margin_x - patch_w), step_x):
            score = float(np.mean(grad_mag[y:y + patch_h, x:x + patch_w]))
            if score > best_score:
                best_score = score
                best_box = (x, y, patch_w, patch_h)

    return best_box


def render_single_comparison(
    image_name: str,
    panels: List[Tuple[str, np.ndarray, Optional[Tuple[float, float]]]],
    save_path: Path,
) -> None:
    """
    Render a publication-ready 2-row comparison figure for one scene:
      Top row:    Full images with ROI bounding box + PSNR/SSIM subtitle
      Bottom row: Zoomed-in detail crops matching the ROI box
    """
    gt_np = panels[-1][1]
    rx, ry, rw, rh = _select_detail_patch(gt_np)

    fig, axes = plt.subplots(
        2, 4,
        figsize=(16, 7.2),
        gridspec_kw={"height_ratios": [1.35, 1.0], "hspace": 0.14, "wspace": 0.06},
    )

    box_color = "#FF3B30"
    for col, (label, img_np, metrics) in enumerate(panels):
        ax_top = axes[0, col]
        ax_top.imshow(np.clip(img_np, 0.0, 1.0))
        rect = patches.Rectangle((rx, ry), rw, rh, linewidth=1.8, edgecolor=box_color, facecolor="none")
        ax_top.add_patch(rect)

        if metrics is not None:
            psnr_val, ssim_val = metrics
            title = f"{label}\nPSNR: {psnr_val:.2f} dB | SSIM: {ssim_val:.4f}"
        else:
            title = f"{label}\n(Reference)"
        ax_top.set_title(title, fontsize=10.5, fontweight="bold", pad=6)
        ax_top.axis("off")

        ax_bot = axes[1, col]
        crop = np.clip(img_np[ry:ry + rh, rx:rx + rw], 0.0, 1.0)
        ax_bot.imshow(crop)
        for spine in ax_bot.spines.values():
            spine.set_edgecolor(box_color)
            spine.set_linewidth(2.0)
        ax_bot.set_xticks([])
        ax_bot.set_yticks([])
        ax_bot.set_xlabel("Zoomed Detail ROI", fontsize=9, labelpad=4)

    fig.suptitle(f"NH-HAZE Test Scene: {image_name}", fontsize=13, fontweight="bold", y=0.99)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def render_combined_grid(
    scene_records: List[Dict],
    save_path: Path,
) -> None:
    """Render a multi-scene summary grid (all test images) with inset zoom overlays."""
    n_rows = len(scene_records)
    if n_rows == 0:
        return

    fig, axes = plt.subplots(n_rows, 4, figsize=(16, 3.2 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    box_color = "#FF3B30"
    col_headers = ["Hazy Input", "Baseline (SmoothL1, 256)", "Modified (L1+VGG+SSIM, 512)", "Ground Truth"]

    for row_idx, rec in enumerate(scene_records):
        panels = rec["panels"]
        gt_np = panels[-1][1]
        rx, ry, rw, rh = _select_detail_patch(gt_np)

        for col_idx, (label, img_np, metrics) in enumerate(panels):
            ax = axes[row_idx, col_idx]
            ax.imshow(np.clip(img_np, 0.0, 1.0))
            rect = patches.Rectangle((rx, ry), rw, rh, linewidth=1.4, edgecolor=box_color, facecolor="none")
            ax.add_patch(rect)

            # Bottom-right zoomed inset overlay
            inset_ax = ax.inset_axes([0.62, 0.03, 0.35, 0.35])
            inset_ax.imshow(np.clip(img_np[ry:ry + rh, rx:rx + rw], 0.0, 1.0))
            inset_ax.set_xticks([])
            inset_ax.set_yticks([])
            for spine in inset_ax.spines.values():
                spine.set_edgecolor(box_color)
                spine.set_linewidth(1.5)

            if row_idx == 0:
                ax.set_title(col_headers[col_idx], fontsize=11, fontweight="bold", pad=8)

            if metrics is not None:
                psnr_val, ssim_val = metrics
                ax.text(
                    0.02, 0.96,
                    f"{psnr_val:.2f} dB / {ssim_val:.4f}",
                    transform=ax.transAxes,
                    fontsize=8.5,
                    fontweight="bold",
                    color="white",
                    va="top",
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="black", alpha=0.65, edgecolor="none"),
                )

            if col_idx == 0:
                ax.set_ylabel(rec["image_name"], fontsize=10, fontweight="bold", labelpad=6)
                ax.set_xticks([])
                ax.set_yticks([])
            else:
                ax.axis("off")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _load_training_csv(csv_path: str) -> Optional[Dict[str, List[float]]]:
    if not csv_path or not os.path.exists(csv_path):
        return None
    epochs, losses, psnrs, ssims = [], [], [], []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(int(row["epoch"]))
            losses.append(float(row["train_loss"]))
            psnrs.append(float(row["val_psnr"]))
            ssims.append(float(row["val_ssim"]))
    if not epochs:
        return None
    return {"epoch": epochs, "train_loss": losses, "val_psnr": psnrs, "val_ssim": ssims}


def plot_training_curves(baseline_log: str, modified_log: str, save_path: Path) -> None:
    """Plot training loss, validation PSNR, and validation SSIM curves across epochs."""
    base_data = _load_training_csv(baseline_log)
    mod_data = _load_training_csv(modified_log)

    if base_data is None and mod_data is None:
        print(f"Warning: No training logs found at '{baseline_log}' or '{modified_log}'; skipping training curves.")
        return

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    series = []
    if base_data is not None:
        series.append(("Baseline (SmoothL1, 256)", base_data, "#1f77b4"))
    if mod_data is not None:
        series.append(("Modified (L1+VGG+SSIM, 512)", mod_data, "#d62728"))

    # 1. Training Loss
    ax_loss = axes[0]
    for name, data, color in series:
        ax_loss.plot(data["epoch"], data["train_loss"], label=name, color=color, linewidth=1.8)
    ax_loss.set_title("Training Loss", fontsize=11.5, fontweight="bold")
    ax_loss.set_xlabel("Epoch", fontsize=10)
    ax_loss.set_ylabel("Loss", fontsize=10)
    ax_loss.grid(True, linestyle="--", alpha=0.35)
    ax_loss.legend(fontsize=8.5)

    # 2. Validation PSNR
    ax_psnr = axes[1]
    for name, data, color in series:
        ax_psnr.plot(data["epoch"], data["val_psnr"], label=name, color=color, linewidth=1.8)
        best_idx = int(np.argmax(data["val_psnr"]))
        ax_psnr.scatter(
            [data["epoch"][best_idx]],
            [data["val_psnr"][best_idx]],
            color=color,
            marker="*",
            s=95,
            zorder=5,
            label=f"{name.split()[0]} Peak: {data['val_psnr'][best_idx]:.2f} dB",
        )
    ax_psnr.set_title("Validation PSNR (dB)", fontsize=11.5, fontweight="bold")
    ax_psnr.set_xlabel("Epoch", fontsize=10)
    ax_psnr.set_ylabel("PSNR (dB)", fontsize=10)
    ax_psnr.grid(True, linestyle="--", alpha=0.35)
    ax_psnr.legend(fontsize=8.5)

    # 3. Validation SSIM
    ax_ssim = axes[2]
    for name, data, color in series:
        ax_ssim.plot(data["epoch"], data["val_ssim"], label=name, color=color, linewidth=1.8)
        best_idx = int(np.argmax(data["val_ssim"]))
        ax_ssim.scatter(
            [data["epoch"][best_idx]],
            [data["val_ssim"][best_idx]],
            color=color,
            marker="*",
            s=95,
            zorder=5,
            label=f"{name.split()[0]} Peak: {data['val_ssim'][best_idx]:.4f}",
        )
    ax_ssim.set_title("Validation SSIM", fontsize=11.5, fontweight="bold")
    ax_ssim.set_xlabel("Epoch", fontsize=10)
    ax_ssim.set_ylabel("SSIM", fontsize=10)
    ax_ssim.grid(True, linestyle="--", alpha=0.35)
    ax_ssim.legend(fontsize=8.5)

    fig.suptitle("GridDehazeNet on NH-HAZE: Training & Validation Dynamics", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved training curves plot to: {save_path}")


def main() -> None:
    args = parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(args.use_amp and torch.cuda.is_available())
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"--- Running NH-HAZE Evaluation on {device} (AMP={amp_enabled}) ---")
    test_dataset = ValData(val_data_dir=args.test_dir, list_file=args.test_list)
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    baseline_net = _build_and_load_model(args, args.baseline_ckpt, device)
    modified_net = _build_and_load_model(args, args.modified_ckpt, device)

    rows: List[Dict[str, object]] = []
    scene_records: List[Dict] = []

    with torch.no_grad():
        for haze, gt, image_name_tuple in test_loader:
            image_name = image_name_tuple[0]
            haze_dev = haze.to(device, non_blocking=True)

            with autocast_context(enabled=amp_enabled, device_type=device.type):
                base_pred = baseline_net(haze_dev)
                mod_pred = modified_net(haze_dev)

            haze_vis_np = _tensor_to_np_rgb(haze * 0.5 + 0.5)
            gt_np = _tensor_to_np_rgb(gt)
            base_np = _tensor_to_np_rgb(base_pred)
            mod_np = _tensor_to_np_rgb(mod_pred)

            hazy_psnr = float(peak_signal_noise_ratio(gt_np, haze_vis_np, data_range=1.0))
            hazy_ssim = float(structural_similarity(haze_vis_np, gt_np, channel_axis=2, data_range=1.0))

            base_psnr = float(peak_signal_noise_ratio(gt_np, base_np, data_range=1.0))
            base_ssim = float(structural_similarity(base_np, gt_np, channel_axis=2, data_range=1.0))

            mod_psnr = float(peak_signal_noise_ratio(gt_np, mod_np, data_range=1.0))
            mod_ssim = float(structural_similarity(mod_np, gt_np, channel_axis=2, data_range=1.0))

            _save_np_png(base_np, output_dir / "baseline" / image_name)
            _save_np_png(mod_np, output_dir / "modified" / image_name)

            rows.append({
                "image": image_name,
                "hazy_psnr": hazy_psnr,
                "hazy_ssim": hazy_ssim,
                "baseline_psnr": base_psnr,
                "baseline_ssim": base_ssim,
                "modified_psnr": mod_psnr,
                "modified_ssim": mod_ssim,
                "psnr_gain": mod_psnr - base_psnr,
                "ssim_gain": mod_ssim - base_ssim,
            })

            panels = [
                ("Hazy Input", haze_vis_np, (hazy_psnr, hazy_ssim)),
                ("Baseline (SmoothL1)", base_np, (base_psnr, base_ssim)),
                ("Modified (L1+VGG+SSIM)", mod_np, (mod_psnr, mod_ssim)),
                ("Ground Truth", gt_np, None),
            ]
            scene_records.append({"image_name": image_name, "panels": panels})

            stem = Path(image_name).stem
            render_single_comparison(
                image_name=image_name,
                panels=panels,
                save_path=output_dir / "comparisons" / f"compare_{stem}.png",
            )

    # Compute mean row across test scenes
    mean_row = {
        "image": "MEAN",
        "hazy_psnr": float(np.mean([r["hazy_psnr"] for r in rows])),
        "hazy_ssim": float(np.mean([r["hazy_ssim"] for r in rows])),
        "baseline_psnr": float(np.mean([r["baseline_psnr"] for r in rows])),
        "baseline_ssim": float(np.mean([r["baseline_ssim"] for r in rows])),
        "modified_psnr": float(np.mean([r["modified_psnr"] for r in rows])),
        "modified_ssim": float(np.mean([r["modified_ssim"] for r in rows])),
        "psnr_gain": float(np.mean([r["psnr_gain"] for r in rows])),
        "ssim_gain": float(np.mean([r["ssim_gain"] for r in rows])),
    }

    csv_path = output_dir / "metrics_summary.csv"
    fieldnames = [
        "image",
        "hazy_psnr",
        "hazy_ssim",
        "baseline_psnr",
        "baseline_ssim",
        "modified_psnr",
        "modified_ssim",
        "psnr_gain",
        "ssim_gain",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows + [mean_row]:
            formatted = {
                k: (f"{v:.4f}" if isinstance(v, float) else v)
                for k, v in r.items()
            }
            writer.writerow(formatted)

    print("\n--- NH-HAZE Test Evaluation Summary ---")
    header = f"{'Image':<10} | {'Hazy PSNR/SSIM':<18} | {'Baseline PSNR/SSIM':<20} | {'Modified PSNR/SSIM':<20} | {'Gain (PSNR / SSIM)':<18}"
    print(header)
    print("-" * len(header))
    for r in rows + [mean_row]:
        print(
            f"{str(r['image']):<10} | "
            f"{r['hazy_psnr']:>6.2f} / {r['hazy_ssim']:<6.4f}   | "
            f"{r['baseline_psnr']:>6.2f} / {r['baseline_ssim']:<6.4f}     | "
            f"{r['modified_psnr']:>6.2f} / {r['modified_ssim']:<6.4f}     | "
            f"{r['psnr_gain']:>+6.2f} / {r['ssim_gain']:>+7.4f}"
        )

    print(f"\nSaved metrics summary CSV to: {csv_path}")

    combined_grid_path = output_dir / "comparison_grid.png"
    render_combined_grid(scene_records, combined_grid_path)
    print(f"Saved combined comparison grid to: {combined_grid_path}")

    plot_training_curves(
        baseline_log=args.baseline_log,
        modified_log=args.modified_log,
        save_path=output_dir / "training_curves.png",
    )


if __name__ == "__main__":
    main()
