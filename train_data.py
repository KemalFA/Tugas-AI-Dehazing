"""
paper: GridDehazeNet: Attention-Based Multi-Scale Network for Image Dehazing
file: train_data.py
about: build the NH-HAZE training dataset with configurable crop size and flips
author: Xiaohong Liu
date: 01/08/19
"""

# --- Imports --- #
import os
import random
from random import randrange

import torch.utils.data as data
from PIL import Image
from torchvision.transforms import Compose, Normalize, ToTensor

try:
    _FLIP_LR = Image.Transpose.FLIP_LEFT_RIGHT
except AttributeError:
    _FLIP_LR = Image.FLIP_LEFT_RIGHT


def _normalize_crop_size(crop_size):
    """Accept an int or (width, height) sequence and return (crop_width, crop_height)."""
    if isinstance(crop_size, int):
        return (crop_size, crop_size)
    if len(crop_size) == 1:
        return (int(crop_size[0]), int(crop_size[0]))
    if len(crop_size) == 2:
        return (int(crop_size[0]), int(crop_size[1]))
    raise ValueError(f"Expected int or 2-element crop_size, got {crop_size}")


# --- Training dataset --- #
class TrainData(data.Dataset):
    def __init__(
        self,
        crop_size=256,
        train_data_dir='./data/train',
        list_file=None,
        repeat_factor=1,
    ):
        super().__init__()
        if list_file is None:
            list_file = os.path.join(train_data_dir, 'train_list.txt')
            if not os.path.exists(list_file):
                legacy_list = os.path.join(train_data_dir, 'trainlist.txt')
                if os.path.exists(legacy_list):
                    list_file = legacy_list

        with open(list_file, 'r', encoding='utf-8') as f:
            image_names = [line.strip() for line in f if line.strip()]

        if not image_names:
            raise ValueError(f"Training list file is empty: {list_file}")

        self.image_names = image_names
        self.crop_size = _normalize_crop_size(crop_size)
        self.train_data_dir = train_data_dir
        self.repeat_factor = max(1, int(repeat_factor))

        self.transform_haze = Compose([
            ToTensor(),
            Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
        self.transform_gt = Compose([ToTensor()])

    def _resolve_gt_path(self, name):
        gt_path = os.path.join(self.train_data_dir, 'gt', name)
        if os.path.exists(gt_path):
            return gt_path
        clear_path = os.path.join(self.train_data_dir, 'clear', name)
        if os.path.exists(clear_path):
            return clear_path
        raise FileNotFoundError(f"Ground truth image not found for '{name}' in '{self.train_data_dir}'.")

    def get_images(self, index):
        crop_width, crop_height = self.crop_size
        name = self.image_names[index % len(self.image_names)]

        haze_path = os.path.join(self.train_data_dir, 'hazy', name)
        gt_path = self._resolve_gt_path(name)

        with Image.open(haze_path) as h_img:
            haze_img = h_img.convert('RGB')
        with Image.open(gt_path) as g_img:
            gt_img = g_img.convert('RGB')

        width, height = haze_img.size
        if width < crop_width or height < crop_height:
            raise ValueError(
                f"Image '{name}' ({width}x{height}) is smaller than crop size ({crop_width}x{crop_height})."
            )

        # --- Random spatial crop (identical for hazy and GT) --- #
        x = randrange(0, width - crop_width + 1)
        y = randrange(0, height - crop_height + 1)
        haze_crop = haze_img.crop((x, y, x + crop_width, y + crop_height))
        gt_crop = gt_img.crop((x, y, x + crop_width, y + crop_height))

        # --- Random horizontal flip (identical for hazy and GT) --- #
        if random.random() < 0.5:
            haze_crop = haze_crop.transpose(_FLIP_LR)
            gt_crop = gt_crop.transpose(_FLIP_LR)

        # --- Transform to tensor: hazy in [-1, 1], gt in [0, 1] --- #
        haze = self.transform_haze(haze_crop)
        gt = self.transform_gt(gt_crop)

        if haze.shape[0] != 3 or gt.shape[0] != 3:
            raise ValueError(f"Expected 3-channel RGB tensors for '{name}', got {haze.shape} and {gt.shape}.")

        return haze, gt

    def __getitem__(self, index):
        return self.get_images(index)

    def __len__(self):
        return len(self.image_names) * self.repeat_factor
