"""Input directory scanner, content hashing, and lightweight EXIF orientation reader."""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image, UnidentifiedImageError

SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
    ".bmp",
}

EXIF_ORIENTATION_TAG = 274


@dataclass(slots=True)
class ScannedFile:
    """Metadata for a discovered image file."""

    image_id: str
    path: Path
    relative_path: Path
    size_bytes: int
    exif_orientation: int = 1
    error: str | None = None


def compute_content_hash(path: Path, chunk_size: int = 1 << 16) -> str:
    """Compute a fast, deterministic blake2b content hash for an image file."""
    size = path.stat().st_size
    hasher = hashlib.blake2b(digest_size=16)
    hasher.update(size.to_bytes(8, "little", signed=False))
    with path.open("rb") as f:
        if size <= chunk_size * 4:
            while chunk := f.read(chunk_size):
                hasher.update(chunk)
        else:
            hasher.update(f.read(chunk_size))
            f.seek(size // 2)
            hasher.update(f.read(chunk_size))
            f.seek(max(0, size - chunk_size))
            hasher.update(f.read(chunk_size))
    return hasher.hexdigest()


def read_exif_orientation(path: Path) -> int:
    """Read EXIF orientation tag (1-8) without decoding pixel buffers."""
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            if exif:
                val = exif.get(EXIF_ORIENTATION_TAG, 1)
                if isinstance(val, int) and 1 <= val <= 8:
                    return val
    except (UnidentifiedImageError, OSError, ValueError):
        raise
    except Exception:
        return 1
    return 1


def iter_image_paths(input_dir: Path, recursive: bool = False) -> Iterable[Path]:
    """Yield supported image paths sorted deterministically."""
    iterator = input_dir.rglob("*") if recursive else input_dir.iterdir()
    paths = [
        p
        for p in iterator
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    paths.sort()
    return paths


def _scan_one(path: Path, input_dir: Path) -> ScannedFile:
    rel = path.relative_to(input_dir)
    try:
        size_bytes = path.stat().st_size
        image_id = compute_content_hash(path)
        orientation = read_exif_orientation(path)
        return ScannedFile(
            image_id=image_id,
            path=path,
            relative_path=rel,
            size_bytes=size_bytes,
            exif_orientation=orientation,
            error=None,
        )
    except Exception as exc:
        fallback_id = hashlib.blake2b(str(path).encode("utf-8"), digest_size=16).hexdigest()
        return ScannedFile(
            image_id=fallback_id,
            path=path,
            relative_path=rel,
            size_bytes=0,
            exif_orientation=1,
            error=f"Scan/EXIF error: {exc}",
        )


def scan_directory(
    input_dir: Path,
    recursive: bool = False,
    workers: int = 8,
) -> list[ScannedFile]:
    """Scan input_dir for supported images, compute hashes, and read EXIF orientation."""
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    paths = list(iter_image_paths(input_dir, recursive=recursive))
    if not paths:
        return []
    if workers <= 1 or len(paths) <= 8:
        return [_scan_one(p, input_dir) for p in paths]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda p: _scan_one(p, input_dir), paths))
