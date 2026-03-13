#!/usr/bin/env python3
"""Crop red tomato regions from images.

This script processes images from an input directory, detects red tomato regions
using HSV color thresholding, and crops the largest red region (assumed to be
the tomato) from each image. Cropped images are saved to the output directory.

Usage:
    python crop_red_tomato_images.py --input-dir /path/to/input --output-dir /path/to/output

Options:
    --min-red-ratio  Minimum fraction of red pixels in the region to qualify (default: 0.01).
    --min-red-pixels Minimum number of red pixels in the region (default: 100).
    --min-crop-size  Minimum width/height of cropped region in pixels (default: 50).
    --extensions     Comma-separated list of image extensions to consider (default: jpg,jpeg,png).

Note: Assumes the largest red region is the tomato. May not work for multiple tomatoes
or complex scenes.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import cv2
import numpy as np


def _iter_image_files(root: Path, extensions: List[str]) -> Iterable[Path]:
    """Yield image paths from a directory tree matching the allowed extensions."""
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if any(fn.lower().endswith(ext) for ext in extensions):
                yield Path(dirpath) / fn


def _find_red_mask(img: np.ndarray) -> np.ndarray:
    """Compute red color mask in HSV space."""
    if img is None or img.size == 0:
        return np.zeros((1, 1), dtype=np.uint8)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Red hues: two ranges due to HSV wrap-around
    lower_red1 = np.array([0, 80, 50], dtype=np.uint8)
    upper_red1 = np.array([10, 255, 255], dtype=np.uint8)
    lower_red2 = np.array([160, 80, 50], dtype=np.uint8)
    upper_red2 = np.array([180, 255, 255], dtype=np.uint8)

    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask = cv2.bitwise_or(mask1, mask2)

    # Reduce noise
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    return mask


def _find_largest_red_region(
    img: np.ndarray, mask: np.ndarray, min_red_ratio: float, min_red_pixels: int, min_crop_size: int
) -> Optional[Tuple[int, int, int, int]]:
    """Find the bounding box of the largest red region that meets criteria."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    # Sort contours by area descending
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_red_pixels:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        if w < min_crop_size or h < min_crop_size:
            continue

        # Check red pixel ratio in the bounding box
        roi_mask = mask[y:y+h, x:x+w]
        red_pixels = cv2.countNonZero(roi_mask)
        total_pixels = w * h
        if red_pixels / float(total_pixels) < min_red_ratio:
            continue

        return (x, y, w, h)

def _add_padding_to_bbox(
    bbox: Tuple[int, int, int, int], img_shape: Tuple[int, int, int], padding: int
) -> Tuple[int, int, int, int]:
    """Add padding around the bounding box, ensuring it stays within image bounds."""
    x, y, w, h = bbox
    height, width = img_shape[:2]

    x = max(0, x - padding)
    y = max(0, y - padding)
    w = min(width - x, w + 2 * padding)
    h = min(height - y, h + 2 * padding)

    return (x, y, w, h)


def _crop_and_save(img: np.ndarray, bbox: Tuple[int, int, int, int], output_path: Path) -> None:
    """Crop the image using the bounding box and save to output path."""
    x, y, w, h = bbox
    cropped = img[y:y+h, x:x+w]
    cv2.imwrite(str(output_path), cropped)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Crop red tomato regions from images in an input folder and save to output folder."
    )
    parser.add_argument("--input-dir", required=True, type=Path, help="Directory containing source images.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory to save cropped images into.")
    parser.add_argument(
        "--min-red-ratio",
        type=float,
        default=0.01,
        help="Minimum ratio of red pixels in the cropped region (0-1).",
    )
    parser.add_argument(
        "--min-red-pixels",
        type=int,
        default=100,
        help="Minimum number of red pixels in the cropped region.",
    )
    parser.add_argument(
        "--min-crop-size",
        type=int,
        default=50,
        help="Minimum width/height of the cropped region in pixels.",
    )
    parser.add_argument(
        "--padding",
        type=int,
        default=20,
        help="Number of pixels to add as padding around the bounding box.",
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

    cropped = 0
    scanned = 0

    for img_path in _iter_image_files(input_dir, extensions):
        scanned += 1
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        mask = _find_red_mask(img)
        bbox = _find_largest_red_region(img, mask, args.min_red_ratio, args.min_red_pixels, args.min_crop_size)

        if bbox is not None:
            bbox = _add_padding_to_bbox(bbox, img.shape, args.padding)
            # Use original filename with '_cropped' suffix
            stem = img_path.stem
            suffix = img_path.suffix
            output_filename = f"{stem}_cropped{suffix}"
            output_path = output_dir / output_filename
            _crop_and_save(img, bbox, output_path)
            cropped += 1

    print(f"Scanned {scanned} images; cropped and saved {cropped} images to {output_dir}.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
