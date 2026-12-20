"""PyTorch Dataset extracting 4-channel patches and 10 classical features."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from photosort.features import extract_classical_features
from photosort.tiling import extract_model_patches, score_tiles


@dataclass(slots=True)
class DatasetSample:
    path: Path
    sharpness_label: int
    exposure_label: int
    bucket: str


class PhotoQualityDataset(Dataset):
    """Loads working-scale images, computes classical scalars, and returns salient 4ch patches."""

    def __init__(
        self,
        manifest_path: Path,
        split: str,
        image_size: int = 1024,
        patch_size: int = 224,
        augment: bool = False,
        seed: int = 42,
        preload: bool = True,
    ) -> None:
        self.root_dir = manifest_path.parent
        self.split = split
        self.image_size = image_size
        self.patch_size = patch_size
        self.augment = augment
        self.rng = np.random.default_rng(seed)

        self.samples: list[DatasetSample] = []
        with manifest_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["split"] == split:
                    p = Path(row["path"])
                    full_p = p if p.is_absolute() else (self.root_dir / p)
                    self.samples.append(
                        DatasetSample(
                            path=full_p,
                            sharpness_label=int(row["sharpness_label"]),
                            exposure_label=int(row["exposure_label"]),
                            bucket=row["bucket"],
                        )
                    )

        self._cache: list[tuple[np.ndarray, np.ndarray]] | None = None
        if preload and self.samples:
            self._cache = [self._prepare_sample(s) for s in self.samples]

    def _prepare_sample(self, sample: DatasetSample) -> tuple[np.ndarray, np.ndarray]:
        bgr = cv2.imdecode(np.fromfile(str(sample.path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read training image: {sample.path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        h, w = rgb.shape[:2]
        if max(h, w) > self.image_size:
            scale = self.image_size / float(max(h, w))
            rgb = cv2.resize(
                rgb,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )

        feats = extract_classical_features(rgb)
        tiles = score_tiles(rgb, grid=(3, 3), center_weight_strength=0.35)
        patches, _ = extract_model_patches(
            rgb,
            tiles=tiles,
            patch_size=self.patch_size,
            top_tile_ratio=0.35,
            max_patches=3 if self.augment else 1,
        )
        return patches.astype(np.float16), feats.to_vector()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sample = self.samples[idx]
        if self._cache is not None:
            patches_fp16, scalar_vec = self._cache[idx]
            patches = patches_fp16.astype(np.float32)
        else:
            patches_fp16, scalar_vec = self._prepare_sample(sample)
            patches = patches_fp16.astype(np.float32)

        patch_idx = int(self.rng.integers(0, patches.shape[0])) if self.augment else 0
        patch = patches[patch_idx]

        # Safe label-preserving geometric augmentations ONLY (no resize, blur, sharpen, or color shift)
        if self.augment:
            if self.rng.random() < 0.5:
                patch = patch[:, :, ::-1].copy()
            if self.rng.random() < 0.25:
                patch = patch[:, ::-1, :].copy()

        return (
            torch.from_numpy(np.ascontiguousarray(patch)),
            torch.from_numpy(scalar_vec.copy()),
            torch.tensor(sample.sharpness_label, dtype=torch.long),
            torch.tensor(sample.exposure_label, dtype=torch.long),
        )
