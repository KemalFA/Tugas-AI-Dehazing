"""
paper: GridDehazeNet: Attention-Based Multi-Scale Network for Image Dehazing
file: val_data.py
about: build the validation/test dataset with dynamic paths and mod-16 alignment
author: Xiaohong Liu
date: 01/08/19
"""

# --- Imports --- #
import os

import torch.nn.functional as F
import torch.utils.data as data
from PIL import Image
from torchvision.transforms import Compose, Normalize, ToTensor


def ensure_divisible_by_16(tensor):
    """Reflection-pad a [C, H, W] tensor on bottom/right so H and W are divisible by 16."""
    _, height, width = tensor.shape
    pad_h = (16 - height % 16) % 16
    pad_w = (16 - width % 16) % 16
    if pad_h == 0 and pad_w == 0:
        return tensor
    return F.pad(tensor.unsqueeze(0), (0, pad_w, 0, pad_h), mode='reflect').squeeze(0)


# --- Validation/test dataset --- #
class ValData(data.Dataset):
    def __init__(self, val_data_dir='./data/val', list_file=None):
        super().__init__()
        if list_file is None:
            for candidate in ('val_list.txt', 'test_list.txt', 'list.txt'):
                candidate_path = os.path.join(val_data_dir, candidate)
                if os.path.exists(candidate_path):
                    list_file = candidate_path
                    break
            if list_file is None:
                raise FileNotFoundError(
                    f"Could not find val_list.txt or test_list.txt in '{val_data_dir}'. "
                    "Pass `list_file` explicitly."
                )

        with open(list_file, 'r', encoding='utf-8') as f:
            image_names = [line.strip() for line in f if line.strip()]

        if not image_names:
            raise ValueError(f"Validation/test list file is empty: {list_file}")

        self.image_names = image_names
        self.val_data_dir = val_data_dir
        self.list_file = list_file

        self.transform_haze = Compose([
            ToTensor(),
            Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
        self.transform_gt = Compose([ToTensor()])

    def _resolve_gt_path(self, name):
        gt_path = os.path.join(self.val_data_dir, 'gt', name)
        if os.path.exists(gt_path):
            return gt_path
        clear_path = os.path.join(self.val_data_dir, 'clear', name)
        if os.path.exists(clear_path):
            return clear_path
        raise FileNotFoundError(f"Ground truth image not found for '{name}' in '{self.val_data_dir}'.")

    def get_images(self, index):
        name = self.image_names[index]
        haze_path = os.path.join(self.val_data_dir, 'hazy', name)
        gt_path = self._resolve_gt_path(name)

        with Image.open(haze_path) as h_img:
            haze_img = h_img.convert('RGB')
        with Image.open(gt_path) as g_img:
            gt_img = g_img.convert('RGB')

        haze = ensure_divisible_by_16(self.transform_haze(haze_img))
        gt = ensure_divisible_by_16(self.transform_gt(gt_img))

        return haze, gt, name

    def __getitem__(self, index):
        return self.get_images(index)

    def __len__(self):
        return len(self.image_names)
