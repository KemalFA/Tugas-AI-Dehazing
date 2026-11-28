"""
Modular loss functions for GridDehazeNet experiments on NH-HAZE.

Supports two experiment modes:
  - baseline: SmoothL1Loss only
  - modified: SmoothL1Loss + lambda_vgg * PerceptualLoss(VGG16) + lambda_ssim * (1 - MS_SSIM/SSIM)
"""

import contextlib
import torch
import torch.nn as nn
from pytorch_msssim import MS_SSIM, SSIM

from perceptual import LossNetwork


def _disable_autocast():
    """Force float32 execution for perceptual and SSIM losses under AMP."""
    if not torch.cuda.is_available():
        return contextlib.nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=False)
    return torch.cuda.amp.autocast(enabled=False)


class DehazeLoss(nn.Module):
    """Combined loss for baseline and modified GridDehazeNet training."""

    def __init__(
        self,
        exp_mode: str = "baseline",
        lambda_vgg: float = 0.04,
        lambda_ssim: float = 0.5,
        ssim_mode: str = "ms_ssim",
    ):
        super().__init__()
        if exp_mode not in ("baseline", "modified"):
            raise ValueError(f"Unsupported exp_mode '{exp_mode}'. Choose 'baseline' or 'modified'.")
        if ssim_mode not in ("ms_ssim", "ssim"):
            raise ValueError(f"Unsupported ssim_mode '{ssim_mode}'. Choose 'ms_ssim' or 'ssim'.")

        self.exp_mode = exp_mode
        self.lambda_vgg = float(lambda_vgg)
        self.lambda_ssim = float(lambda_ssim)
        self.ssim_mode = ssim_mode

        self.smooth_l1 = nn.SmoothL1Loss()

        if self.exp_mode == "modified":
            self.perceptual_loss = LossNetwork()
            self.ms_ssim = MS_SSIM(data_range=1.0, size_average=True, channel=3)
            self.ssim = SSIM(data_range=1.0, size_average=True, channel=3)
        else:
            self.perceptual_loss = None
            self.ms_ssim = None
            self.ssim = None

    def forward(self, dehaze: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        with _disable_autocast():
            dehaze_fp32 = dehaze.float()
            gt_fp32 = gt.float()

            l1_loss = self.smooth_l1(dehaze_fp32, gt_fp32)
            if self.exp_mode == "baseline":
                return l1_loss

            vgg_loss = self.perceptual_loss(dehaze_fp32, gt_fp32)

            dehaze_clamped = torch.clamp(dehaze_fp32, 0.0, 1.0)
            gt_clamped = torch.clamp(gt_fp32, 0.0, 1.0)

            # MS-SSIM requires spatial dimensions > 160 due to 4x 2-stride pooling
            min_dim = min(dehaze_clamped.shape[-2], dehaze_clamped.shape[-1])
            if self.ssim_mode == "ms_ssim" and min_dim > 160:
                ssim_score = self.ms_ssim(dehaze_clamped, gt_clamped)
            else:
                ssim_score = self.ssim(dehaze_clamped, gt_clamped)

            ssim_loss = 1.0 - ssim_score
            return l1_loss + self.lambda_vgg * vgg_loss + self.lambda_ssim * ssim_loss
