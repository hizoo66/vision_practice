#!/usr/bin/env python3
"""Extract images containing red tomatoes.

This script scans an input directory for image files. For each image, it
computes a simple red-color mask in HSV space and, if the red-pixel ratio
exceeds a configurable threshold, copies the image into the output directory.

Usage:
    python extract_red_tomato_images.py --input-dir /path/to/input --output-dir /path/to/output

Options:
    --min-red-ratio  Minimum fraction of red pixels in the image to qualify (default: 0.01).
    --min-red-pixels Minimum number of red pixels (default: 100).
    --extensions     Comma-separated list of image extensions to consider (default: jpg,jpeg,png).

Note: This is a simple heuristic based on red coloration and may not work for
all tomato images (lighting, white balance, etc.).
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from typing import Iterable, List

import cv2
import numpy as np


def _iter_image_files(root: Path, extensions: List[str]) -> Iterable[Path]:
    """Yield image paths from a directory tree matching the allowed extensions."""
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if any(fn.lower().endswith(ext) for ext in extensions):
                yield Path(dirpath) / fn


def _has_red_tomato(img: np.ndarray, min_red_ratio: float, min_red_pixels: int) -> bool:
    """Return True if image contains enough red pixels to consider it a tomato image."""
    if img is None or img.size == 0:
        return False

    # Convert to HSV and threshold for red hues.
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Red can wrap around the hue boundary (0 and 180). We'll capture both ranges.
    lower_red1 = np.array([0, 80, 50], dtype=np.uint8)
    upper_red1 = np.array([10, 255, 255], dtype=np.uint8)
    lower_red2 = np.array([160, 80, 50], dtype=np.uint8)
    upper_red2 = np.array([180, 255, 255], dtype=np.uint8)

    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask = cv2.bitwise_or(mask1, mask2)

    # Optional: reduce noise
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    red_pixels = int(cv2.countNonZero(mask))
    total_pixels = img.shape[0] * img.shape[1]

    if red_pixels < min_red_pixels:
        return False

    return (red_pixels / float(total_pixels)) >= min_red_ratio


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Copy images that contain red tomatoes from an input folder to an output folder."
    )
    parser.add_argument("--input-dir", required=True, type=Path, help="Directory containing source images.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory to copy matching images into.")
    parser.add_argument(
        "--min-red-ratio",
        type=float,
        default=0.01,
        help="Minimum ratio of red pixels in the image (0-1) to consider it a match.",
    )
    parser.add_argument(
        "--min-red-pixels",
        type=int,
        default=100,
        help="Minimum number of red pixels required to consider it a match.",
    )
    parser.add_argument(
        "--extensions",
        type=str,
        default="jpg,jpeg,png",
        help="Comma-separated list of extensions to search for (case-insensitive).",
    )
    args = parser.parse_args()

    input_dir = args.input_dir
    output_dir = args.output_dir
    extensions = [f".{e.lstrip('.').lower()}" for e in args.extensions.split(",") if e.strip()]

    if not input_dir.exists() or not input_dir.is_dir():
        raise SystemExit(f"Input directory does not exist or is not a directory: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    scanned = 0

    for img_path in _iter_image_files(input_dir, extensions):
        scanned += 1
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        if _has_red_tomato(img, args.min_red_ratio, args.min_red_pixels):
            dest_path = output_dir / img_path.name
            shutil.copy2(img_path, dest_path)
            copied += 1

    print(f"Scanned {scanned} images; copied {copied} images to {output_dir}.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
