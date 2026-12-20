"""Fast reduced-size image decoding with EXIF orientation correction."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from photosort.scanner import ScannedFile


@dataclass(slots=True)
class DecodedImage:
    """Decoded working-scale RGB image and source metadata."""

    scanned: ScannedFile
    rgb: np.ndarray | None
    orig_width: int = 0
    orig_height: int = 0
    error: str | None = None


def _apply_exif_orientation_np(img: np.ndarray, orientation: int) -> np.ndarray:
    """Apply EXIF orientation (1-8) to an HWC numpy array."""
    if orientation == 1:
        return img
    if orientation == 2:
        return np.fliplr(img)
    if orientation == 3:
        return np.rot90(img, 2)
    if orientation == 4:
        return np.flipud(img)
    if orientation == 5:
        return np.transpose(img, (1, 0, 2))
    if orientation == 6:
        return np.rot90(img, 3)
    if orientation == 7:
        return np.rot90(np.fliplr(img), 1)
    if orientation == 8:
        return np.rot90(img, 1)
    return img


def _resize_long_side(rgb: np.ndarray, target_long_side: int) -> np.ndarray:
    """Resize image so its longest side matches target_long_side (only downscales or normalizes)."""
    h, w = rgb.shape[:2]
    long_side = max(h, w)
    if long_side <= 0 or long_side == target_long_side:
        return rgb
    scale = target_long_side / float(long_side)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(rgb, (new_w, new_h), interpolation=interp)


def decode_image(
    path: Path,
    target_long_side: int = 1024,
    exif_orientation: int = 1,
) -> tuple[np.ndarray, int, int]:
    """Fast reduced-size decode to RGB uint8 at consistent working scale."""
    suffix = path.suffix.lower()

    if suffix in {".jpg", ".jpeg"}:
        # Use Pillow DCT draft() for fast 1/2, 1/4, 1/8 JPEG decode
        with Image.open(path) as img:
            orig_w, orig_h = img.size
            if max(orig_w, orig_h) > target_long_side * 1.5:
                img.draft("RGB", (target_long_side, target_long_side))
            if img.mode != "RGB":
                img = img.convert("RGB")
            img = ImageOps.exif_transpose(img)
            rgb = np.asarray(img, dtype=np.uint8)
        rgb = _resize_long_side(rgb, target_long_side)
        return np.ascontiguousarray(rgb), orig_w, orig_h

    # Non-JPEG formats via OpenCV (fast C++ decoder)
    data = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        # Fallback to Pillow (e.g., certain TIFF/WEBP variants)
        with Image.open(path) as img:
            orig_w, orig_h = img.size
            img = ImageOps.exif_transpose(img)
            if img.mode != "RGB":
                img = img.convert("RGB")
            rgb = np.asarray(img, dtype=np.uint8)
            rgb = _resize_long_side(rgb, target_long_side)
            return np.ascontiguousarray(rgb), orig_w, orig_h

    orig_h, orig_w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = _apply_exif_orientation_np(rgb, exif_orientation)
    rgb = _resize_long_side(rgb, target_long_side)
    return np.ascontiguousarray(rgb), orig_w, orig_h


def decode_one(scanned: ScannedFile, target_long_side: int = 1024) -> DecodedImage:
    """Decode a ScannedFile safely, capturing errors instead of raising."""
    if scanned.error is not None:
        return DecodedImage(scanned=scanned, rgb=None, error=scanned.error)
    try:
        rgb, ow, oh = decode_image(
            scanned.path,
            target_long_side=target_long_side,
            exif_orientation=scanned.exif_orientation,
        )
        return DecodedImage(
            scanned=scanned,
            rgb=rgb,
            orig_width=ow,
            orig_height=oh,
            error=None,
        )
    except Exception as exc:
        return DecodedImage(scanned=scanned, rgb=None, error=f"Decode error: {exc}")


def decode_batch(
    scanned_files: list[ScannedFile],
    target_long_side: int = 1024,
    workers: int = 8,
) -> list[DecodedImage]:
    """Decode scanned files in parallel using a thread pool (GIL-free OpenCV/Pillow)."""
    if not scanned_files:
        return []
    if workers <= 1 or len(scanned_files) <= 4:
        return [decode_one(sf, target_long_side=target_long_side) for sf in scanned_files]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(
            pool.map(
                lambda sf: decode_one(sf, target_long_side=target_long_side),
                scanned_files,
            )
        )
