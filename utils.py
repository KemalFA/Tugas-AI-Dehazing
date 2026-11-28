"""
paper: GridDehazeNet: Attention-Based Multi-Scale Network for Image Dehazing
file: utils.py
about: all utilities (modernized for PyTorch 2.x & scikit-image >= 0.20)
author: Xiaohong Liu
date: 01/08/19
"""

# --- Imports --- #
import contextlib
import os
import random
from math import log10

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.utils as utils
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def set_seed(seed=42):
    """Set random seeds for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def autocast_context(enabled=False, device_type="cuda"):
    """Return an AMP autocast context compatible with PyTorch 1.x and 2.x."""
    if not enabled or (device_type == "cuda" and not torch.cuda.is_available()):
        return contextlib.nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type=device_type, enabled=True)
    return torch.cuda.amp.autocast(enabled=True)


def create_grad_scaler(enabled=False, device_type="cuda"):
    """Return a GradScaler compatible with PyTorch 1.x and 2.x."""
    active = bool(enabled and (device_type != "cuda" or torch.cuda.is_available()))
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler(device_type, enabled=active)
        except TypeError:
            return torch.amp.GradScaler(enabled=active)
    return torch.cuda.amp.GradScaler(enabled=active)


def to_psnr(dehaze, gt):
    """Fast tensor-level PSNR calculation for batch monitoring."""
    dehaze_clamped = torch.clamp(dehaze.detach().float(), 0.0, 1.0)
    gt_fp32 = torch.clamp(gt.detach().float(), 0.0, 1.0)
    mse = F.mse_loss(dehaze_clamped, gt_fp32, reduction='none')
    mse_split = torch.split(mse, 1, dim=0)
    mse_list = [max(torch.mean(mse_split[ind]).item(), 1e-10) for ind in range(len(mse_split))]

    intensity_max = 1.0
    psnr_list = [10.0 * log10(intensity_max / m) for m in mse_list]
    return psnr_list


def _tensor_batch_to_numpy(tensor):
    """Convert a [B, C, H, W] tensor in [0, 1] to a list of [H, W, C] float32 arrays."""
    clamped = torch.clamp(tensor.detach().float(), 0.0, 1.0)
    splits = torch.split(clamped, 1, dim=0)
    return [
        t.squeeze(0).permute(1, 2, 0).cpu().numpy()
        for t in splits
    ]


def to_psnr_skimage(dehaze, gt):
    """Compute PSNR per image using skimage.metrics.peak_signal_noise_ratio."""
    dehaze_list_np = _tensor_batch_to_numpy(dehaze)
    gt_list_np = _tensor_batch_to_numpy(gt)
    return [
        float(peak_signal_noise_ratio(gt_np, pred_np, data_range=1.0))
        for pred_np, gt_np in zip(dehaze_list_np, gt_list_np)
    ]


def to_ssim_skimage(dehaze, gt):
    """Compute SSIM per image using skimage.metrics.structural_similarity."""
    dehaze_list_np = _tensor_batch_to_numpy(dehaze)
    gt_list_np = _tensor_batch_to_numpy(gt)
    return [
        float(structural_similarity(pred_np, gt_np, channel_axis=2, data_range=1.0))
        for pred_np, gt_np in zip(dehaze_list_np, gt_list_np)
    ]


def save_image(dehaze, image_name, output_dir):
    """Save a batch of dehazed tensors (clamped to [0, 1]) as PNG images."""
    os.makedirs(output_dir, exist_ok=True)
    dehaze_clamped = torch.clamp(dehaze.detach().float(), 0.0, 1.0)
    dehaze_images = torch.split(dehaze_clamped, 1, dim=0)

    for ind, img_tensor in enumerate(dehaze_images):
        stem = os.path.splitext(os.path.basename(image_name[ind]))[0]
        save_path = os.path.join(output_dir, f"{stem}.png")
        utils.save_image(img_tensor, save_path)


def validation(net, val_data_loader, device, output_dir=None, save_tag=False, use_amp=False):
    """Evaluate model on a validation/test DataLoader and return mean PSNR and SSIM."""
    net.eval()
    psnr_list = []
    ssim_list = []
    device_type = device.type if isinstance(device, torch.device) else "cuda"

    with torch.no_grad():
        for val_data in val_data_loader:
            haze, gt, image_name = val_data
            haze = haze.to(device, non_blocking=True)
            gt = gt.to(device, non_blocking=True)

            with autocast_context(enabled=use_amp, device_type=device_type):
                dehaze = net(haze)

            dehaze = torch.clamp(dehaze.float(), 0.0, 1.0)
            psnr_list.extend(to_psnr_skimage(dehaze, gt))
            ssim_list.extend(to_ssim_skimage(dehaze, gt))

            if save_tag and output_dir is not None:
                save_image(dehaze, image_name, output_dir)

    avr_psnr = sum(psnr_list) / max(len(psnr_list), 1)
    avr_ssim = sum(ssim_list) / max(len(ssim_list), 1)
    return avr_psnr, avr_ssim


def load_checkpoint(net, checkpoint_path, device):
    """Load model weights from either a raw state_dict or a checkpoint dict."""
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict):
        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        elif "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    # Strip 'module.' prefix if checkpoint was saved from nn.DataParallel
    target_is_dp = isinstance(net, torch.nn.DataParallel)
    cleaned_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("module.") and not target_is_dp:
            cleaned_state_dict[k[7:]] = v
        elif not k.startswith("module.") and target_is_dp:
            cleaned_state_dict[f"module.{k}"] = v
        else:
            cleaned_state_dict[k] = v

    net.load_state_dict(cleaned_state_dict)
    return checkpoint


def adjust_learning_rate(optimizer, epoch, step=20, lr_decay=0.5):
    """Decay learning rate by lr_decay every `step` epochs."""
    if step > 0 and epoch > 0 and (epoch % step == 0):
        for param_group in optimizer.param_groups:
            param_group['lr'] *= lr_decay
    return optimizer.param_groups[0]['lr']
