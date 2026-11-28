"""
paper: GridDehazeNet: Attention-Based Multi-Scale Network for Image Dehazing
file: train.py
about: modernized training entrypoint for NH-HAZE with AMP, modular losses, and CSV logging
author: Xiaohong Liu
date: 01/08/19
"""

# --- Imports --- #
import argparse
import csv
import json
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from loss import DehazeLoss
from model import GridDehazeNet
from train_data import TrainData
from utils import (
    adjust_learning_rate,
    autocast_context,
    create_grad_scaler,
    load_checkpoint,
    set_seed,
    validation,
)
from val_data import ValData


def parse_args():
    parser = argparse.ArgumentParser(description='Train GridDehazeNet on NH-HAZE')
    parser.add_argument('--exp_mode', type=str, default='baseline', choices=['baseline', 'modified'],
                        help='Experiment loss mode: baseline (SmoothL1) or modified (SmoothL1 + VGG16 + MS-SSIM)')
    parser.add_argument('--exp_name', type=str, default=None,
                        help='Experiment name for checkpoint/log folder (defaults to exp_mode)')
    parser.add_argument('--crop_size', type=int, nargs='+', default=[256],
                        help='Training crop size (single int or W H, e.g. 256 or 512)')
    parser.add_argument('--train_batch_size', type=int, default=8, help='Training batch size')
    parser.add_argument('--val_batch_size', type=int, default=1, help='Validation batch size')
    parser.add_argument('--epochs', type=int, default=100, help='Total number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-3, help='Initial learning rate')
    parser.add_argument('--lr_step', type=int, default=20, help='LR decay step interval in epochs')
    parser.add_argument('--lr_decay', type=float, default=0.5, help='LR multiplicative decay factor')
    parser.add_argument('--lambda_vgg', type=float, default=0.04, help='Weight for VGG16 perceptual loss')
    parser.add_argument('--lambda_ssim', type=float, default=0.5, help='Weight for (1 - MS-SSIM/SSIM) loss')
    parser.add_argument('--ssim_mode', type=str, default='ms_ssim', choices=['ms_ssim', 'ssim'],
                        help='Structural similarity loss variant in modified mode')
    parser.add_argument('--use_amp', action='store_true',
                        help='Enable Automatic Mixed Precision (recommended for 512x512 on 8GB VRAM)')
    parser.add_argument('--train_dir', type=str, default='./data/train', help='Training data directory')
    parser.add_argument('--val_dir', type=str, default='./data/val', help='Validation data directory')
    parser.add_argument('--train_list', type=str, default=None, help='Optional custom training list file')
    parser.add_argument('--val_list', type=str, default=None, help='Optional custom validation list file')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints', help='Root directory for checkpoints')
    parser.add_argument('--resume', type=str, default=None, help='Optional checkpoint path to resume training')
    parser.add_argument('--repeat_factor', type=int, default=1,
                        help='Dataset repeat factor per epoch (useful for small datasets like NH-HAZE)')
    parser.add_argument('--num_workers', type=int, default=4, help='DataLoader worker processes')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')

    # --- Model architecture hyper-parameters --- #
    parser.add_argument('--network_height', type=int, default=3, help='GridDehazeNet height (rows)')
    parser.add_argument('--network_width', type=int, default=6, help='GridDehazeNet width (columns)')
    parser.add_argument('--num_dense_layer', type=int, default=4, help='Number of dense layers in RDB')
    parser.add_argument('--growth_rate', type=int, default=16, help='Growth rate in RDB')
    return parser.parse_args()


def _unwrap_model(net):
    return net.module if isinstance(net, nn.DataParallel) else net


def main():
    args = parse_args()
    set_seed(args.seed)

    exp_name = args.exp_name if args.exp_name else args.exp_mode
    exp_dir = os.path.join(args.checkpoint_dir, exp_name)
    os.makedirs(exp_dir, exist_ok=True)

    # Save experiment configuration for reproducibility
    config_path = os.path.join(exp_dir, 'config.json')
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(vars(args), f, indent=2)

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    device_type = device.type
    amp_enabled = bool(args.use_amp and torch.cuda.is_available())

    print('--- Training Configuration ---')
    print(f'Experiment:       {exp_name} (mode={args.exp_mode})')
    print(f'Device:           {device} | AMP: {amp_enabled}')
    print(f'Crop size:        {args.crop_size} | Batch size: {args.train_batch_size}')
    print(f'Epochs:           {args.epochs} | LR: {args.learning_rate} (step={args.lr_step}, decay={args.lr_decay})')
    if args.exp_mode == 'modified':
        print(f'Loss weights:     SmoothL1 + {args.lambda_vgg}*VGG16 + {args.lambda_ssim}*(1-{args.ssim_mode.upper()})')
    else:
        print('Loss weights:     SmoothL1 only')
    print(f'Checkpoints dir:  {exp_dir}')

    # --- Network, Loss, Optimizer, AMP Scaler --- #
    net = GridDehazeNet(
        height=args.network_height,
        width=args.network_width,
        num_dense_layer=args.num_dense_layer,
        growth_rate=args.growth_rate,
    ).to(device)

    if torch.cuda.device_count() > 1:
        net = nn.DataParallel(net)

    total_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f'Total trainable parameters: {total_params:,}')

    criterion = DehazeLoss(
        exp_mode=args.exp_mode,
        lambda_vgg=args.lambda_vgg,
        lambda_ssim=args.lambda_ssim,
        ssim_mode=args.ssim_mode,
    ).to(device)

    optimizer = torch.optim.Adam(net.parameters(), lr=args.learning_rate)
    scaler = create_grad_scaler(enabled=amp_enabled, device_type=device_type)

    start_epoch = 0
    best_val_psnr = -1.0

    if args.resume:
        print(f'Resuming from checkpoint: {args.resume}')
        ckpt = load_checkpoint(net, args.resume, device)
        if isinstance(ckpt, dict) and 'optimizer' in ckpt:
            optimizer.load_state_dict(ckpt['optimizer'])
        if isinstance(ckpt, dict) and 'scaler' in ckpt and amp_enabled:
            scaler.load_state_dict(ckpt['scaler'])
        if isinstance(ckpt, dict) and 'epoch' in ckpt:
            start_epoch = int(ckpt['epoch'])
        if isinstance(ckpt, dict) and 'best_val_psnr' in ckpt:
            best_val_psnr = float(ckpt['best_val_psnr'])

    # --- Datasets & DataLoaders --- #
    train_dataset = TrainData(
        crop_size=args.crop_size,
        train_data_dir=args.train_dir,
        list_file=args.train_list,
        repeat_factor=args.repeat_factor,
    )
    val_dataset = ValData(
        val_data_dir=args.val_dir,
        list_file=args.val_list,
    )

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    # --- Prepare CSV Logger --- #
    log_csv_path = os.path.join(exp_dir, 'training_log.csv')
    csv_header = ['epoch', 'train_loss', 'val_psnr', 'val_ssim', 'lr', 'epoch_time_sec']
    if start_epoch == 0 or not os.path.exists(log_csv_path):
        with open(log_csv_path, 'w', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow(csv_header)

    # --- Initial Validation Check (informational only) --- #
    init_psnr, init_ssim = validation(net, val_loader, device, use_amp=amp_enabled)
    print(f'Initial Validation -> PSNR: {init_psnr:.2f} dB | SSIM: {init_ssim:.4f}')

    # --- Training Loop --- #
    best_model_path = os.path.join(exp_dir, 'best_model.pth')
    latest_ckpt_path = os.path.join(exp_dir, 'latest_checkpoint.pth')

    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()
        current_lr = adjust_learning_rate(optimizer, epoch, step=args.lr_step, lr_decay=args.lr_decay)

        net.train()
        running_loss = 0.0
        num_batches = 0

        progress = tqdm(train_loader, desc=f'Epoch [{epoch + 1}/{args.epochs}]', leave=False)
        for haze, gt in progress:
            haze = haze.to(device, non_blocking=True)
            gt = gt.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast_context(enabled=amp_enabled, device_type=device_type):
                dehaze = net(haze)
                loss = criterion(dehaze, gt)

            if amp_enabled:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            loss_val = float(loss.item())
            running_loss += loss_val
            num_batches += 1
            progress.set_postfix(loss=f'{loss_val:.4f}', lr=f'{current_lr:.2e}')

        train_loss = running_loss / max(num_batches, 1)

        # --- End-of-epoch Validation --- #
        val_psnr, val_ssim = validation(net, val_loader, device, use_amp=amp_enabled)
        epoch_time = time.time() - epoch_start

        print(
            f'Epoch [{epoch + 1:03d}/{args.epochs:03d}] '
            f'Loss: {train_loss:.4f} | Val PSNR: {val_psnr:.2f} dB | '
            f'Val SSIM: {val_ssim:.4f} | LR: {current_lr:.2e} | Time: {epoch_time:.1f}s'
        )

        # --- Append to CSV Log --- #
        with open(log_csv_path, 'a', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow([
                epoch + 1,
                f'{train_loss:.6f}',
                f'{val_psnr:.4f}',
                f'{val_ssim:.6f}',
                f'{current_lr:.8f}',
                f'{epoch_time:.2f}',
            ])

        # --- Save Checkpoints --- #
        model_state = _unwrap_model(net).state_dict()
        if val_psnr >= best_val_psnr:
            best_val_psnr = val_psnr
            torch.save(model_state, best_model_path)
            print(f'  -> Saved new best model ({best_val_psnr:.2f} dB) to {best_model_path}')

        torch.save(
            {
                'epoch': epoch + 1,
                'state_dict': model_state,
                'optimizer': optimizer.state_dict(),
                'scaler': scaler.state_dict() if amp_enabled else None,
                'best_val_psnr': best_val_psnr,
            },
            latest_ckpt_path,
        )

    print(f'Training complete! Best Val PSNR: {best_val_psnr:.2f} dB')
    print(f'Training log saved to: {log_csv_path}')


if __name__ == '__main__':
    main()
