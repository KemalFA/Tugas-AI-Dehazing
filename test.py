"""
paper: GridDehazeNet: Attention-Based Multi-Scale Network for Image Dehazing
file: test.py
about: standalone inference and validation script for GridDehazeNet on NH-HAZE
author: Xiaohong Liu
date: 01/08/19
"""

# --- Imports --- #
import argparse
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model import GridDehazeNet
from utils import load_checkpoint, validation
from val_data import ValData


def parse_args():
    parser = argparse.ArgumentParser(description='Test GridDehazeNet on NH-HAZE')
    parser.add_argument('--data_dir', type=str, default='./data/test', help='Test dataset directory')
    parser.add_argument('--list_file', type=str, default='./data/test/test_list.txt', help='Path to test image list')
    parser.add_argument('--checkpoint', type=str, default='./checkpoints/modified/best_model.pth', help='Model checkpoint path')
    parser.add_argument('--output_dir', type=str, default='./results/test_outputs', help='Directory to save dehazed images')
    parser.add_argument('--val_batch_size', type=int, default=1, help='Validation/test batch size')
    parser.add_argument('--num_workers', type=int, default=4, help='DataLoader worker count')
    parser.add_argument('--network_height', type=int, default=3, help='Network height (rows)')
    parser.add_argument('--network_width', type=int, default=6, help='Network width (columns)')
    parser.add_argument('--num_dense_layer', type=int, default=4, help='Dense layers per RDB')
    parser.add_argument('--growth_rate', type=int, default=16, help='Growth rate in RDB')
    parser.add_argument('--use_amp', action='store_true', help='Enable mixed precision inference')
    parser.add_argument('--no_save', action='store_true', help='Disable saving dehazed output PNGs')
    return parser.parse_args()


def main():
    args = parse_args()

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'--- Testing GridDehazeNet on {device} ---')
    print(f'Checkpoint: {args.checkpoint}')
    print(f'Data dir:   {args.data_dir} ({args.list_file})')

    test_dataset = ValData(val_data_dir=args.data_dir, list_file=args.list_file)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    net = GridDehazeNet(
        height=args.network_height,
        width=args.network_width,
        num_dense_layer=args.num_dense_layer,
        growth_rate=args.growth_rate,
    ).to(device)

    if torch.cuda.device_count() > 1:
        net = nn.DataParallel(net)

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    load_checkpoint(net, args.checkpoint, device)

    start_time = time.time()
    val_psnr, val_ssim = validation(
        net,
        test_loader,
        device,
        output_dir=args.output_dir,
        save_tag=not args.no_save,
        use_amp=args.use_amp,
    )
    elapsed = time.time() - start_time

    print(f'Test PSNR: {val_psnr:.2f} dB | Test SSIM: {val_ssim:.4f} | Time: {elapsed:.2f}s')


if __name__ == '__main__':
    main()
