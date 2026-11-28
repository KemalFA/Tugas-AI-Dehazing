"""
Dataset preparation script for NH-HAZE non-homogeneous image dehazing.

Reads raw image pairs (*_hazy.png and *_GT.png) from ./raw_nh_haze/ (or ../NH-HAZE),
performs a strict leak-free split:
  - train: first 45 pairs (01.png - 45.png)
  - val:   next 5 pairs  (46.png - 50.png)
  - test:  last 5 pairs  (51.png - 55.png)
Resizes all images to 1600x1200 (4:3 aspect ratio) using Bicubic interpolation,
and writes processed images + split lists to ./data/{train,val,test}/.
"""

import argparse
import os
import re
from pathlib import Path
from typing import List, Tuple

from PIL import Image

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable


try:
    _BICUBIC = Image.Resampling.BICUBIC
except AttributeError:
    _BICUBIC = Image.BICUBIC


def _natural_pair_key(prefix: str) -> Tuple[int, str]:
    match = re.match(r"^(\d+)", prefix)
    return (int(match.group(1)), prefix) if match else (0, prefix)


def discover_pairs(raw_dir: Path) -> List[Tuple[str, Path, Path]]:
    """Discover and sort (*_hazy.png, *_GT.png) pairs inside raw_dir."""
    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Raw NH-HAZE directory not found: '{raw_dir}'. "
            "Place NH-HAZE files (*_hazy.png and *_GT.png) in './raw_nh_haze/' "
            "or pass '--raw_dir <path>'."
        )

    hazy_files = sorted(raw_dir.glob("*_hazy.*"))
    if not hazy_files:
        raise FileNotFoundError(
            f"No '*_hazy.*' files found in '{raw_dir}'."
        )

    pairs: List[Tuple[str, Path, Path]] = []
    for hazy_path in hazy_files:
        stem = hazy_path.stem
        prefix = stem[: -len("_hazy")]
        gt_candidates = [
            raw_dir / f"{prefix}_GT{hazy_path.suffix}",
            raw_dir / f"{prefix}_gt{hazy_path.suffix}",
            raw_dir / f"{prefix}_GT.png",
            raw_dir / f"{prefix}_gt.png",
        ]
        gt_path = next((p for p in gt_candidates if p.exists()), None)
        if gt_path is None:
            raise FileNotFoundError(
                f"Missing matching ground-truth image for '{hazy_path.name}' in '{raw_dir}'."
            )
        pairs.append((prefix, hazy_path, gt_path))

    pairs.sort(key=lambda item: _natural_pair_key(item[0]))
    return pairs


def process_and_save(
    image_path: Path,
    dest_path: Path,
    target_size: Tuple[int, int],
) -> None:
    """Load an image as RGB, resize to target_size with Bicubic if needed, and save as PNG."""
    with Image.open(image_path) as img:
        rgb_img = img.convert("RGB")
        if rgb_img.size != target_size:
            rgb_img = rgb_img.resize(target_size, resample=_BICUBIC)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        rgb_img.save(dest_path, format="PNG")


def prepare_dataset(
    raw_dir: Path,
    output_dir: Path,
    target_width: int = 1600,
    target_height: int = 1200,
) -> None:
    """Split NH-HAZE into train (45), val (5), test (5) and export resized PNGs + list files."""
    pairs = discover_pairs(raw_dir)
    if len(pairs) != 55:
        raise ValueError(
            f"Expected 55 NH-HAZE image pairs for the 45/5/5 split, found {len(pairs)} in '{raw_dir}'."
        )

    splits = {
        "train": (pairs[:45], "train_list.txt"),
        "val": (pairs[45:50], "val_list.txt"),
        "test": (pairs[50:55], "test_list.txt"),
    }

    target_size = (target_width, target_height)
    print(f"Found {len(pairs)} NH-HAZE pairs in '{raw_dir}'.")
    print(f"Target resolution: {target_width}x{target_height} (Bicubic)")

    for split_name, (split_pairs, list_filename) in splits.items():
        split_dir = output_dir / split_name
        hazy_out_dir = split_dir / "hazy"
        gt_out_dir = split_dir / "gt"
        hazy_out_dir.mkdir(parents=True, exist_ok=True)
        gt_out_dir.mkdir(parents=True, exist_ok=True)

        filenames: List[str] = []
        for prefix, hazy_path, gt_path in tqdm(
            split_pairs, desc=f"Preparing {split_name} ({len(split_pairs)} pairs)"
        ):
            out_name = f"{prefix}.png"
            process_and_save(hazy_path, hazy_out_dir / out_name, target_size)
            process_and_save(gt_path, gt_out_dir / out_name, target_size)
            filenames.append(out_name)

        list_path = split_dir / list_filename
        list_path.write_text("\n".join(filenames) + "\n", encoding="utf-8")
        print(
            f"  [{split_name}] Saved {len(filenames)} pairs "
            f"({filenames[0]} -> {filenames[-1]}) | List: {list_path}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare NH-HAZE dataset with strict 45/5/5 train/val/test split."
    )
    parser.add_argument(
        "--raw_dir",
        type=str,
        default="./raw_nh_haze",
        help="Directory containing raw NH-HAZE *_hazy.png and *_GT.png files.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./data",
        help="Output root directory for processed train/val/test splits.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1600,
        help="Target image width (default: 1600).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=1200,
        help="Target image height (default: 1200).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_dir = Path(args.raw_dir)
    if not raw_dir.exists() and args.raw_dir == "./raw_nh_haze":
        sibling_dir = Path("..") / "NH-HAZE"
        if sibling_dir.exists():
            print(f"'./raw_nh_haze' not found; using sibling dataset directory '{sibling_dir}'.")
            raw_dir = sibling_dir

    prepare_dataset(
        raw_dir=raw_dir,
        output_dir=Path(args.output_dir),
        target_width=args.width,
        target_height=args.height,
    )
    print("Dataset preparation complete.")


if __name__ == "__main__":
    main()
