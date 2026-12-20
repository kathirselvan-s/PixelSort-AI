"""Tile extraction, bokeh-safe aggregation, and 4-channel patch preparation."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from photosort.features import (
    ClassicalFeatures,
    _fast_exposure_stats,
    _fft_hf_ratio,
    compute_edge_channel,
    compute_sharpness_maps,
    scalars_from_maps,
)

# ImageNet mean/std for RGB, plus neutral mean/std for 4th edge channel
RGB_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
RGB_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
EDGE_MEAN = np.float32(0.25)
EDGE_STD = np.float32(0.25)


@dataclass(slots=True)
class TileScore:
    """Classical metrics and spatial metadata for one image tile."""

    row: int
    col: int
    y0: int
    y1: int
    x0: int
    x1: int
    laplacian_var: float
    tenengrad: float
    edge_density: float
    local_contrast: float
    center_weight: float
    salience_score: float


def extract_features_and_tiles(
    rgb: np.ndarray,
    grid: tuple[int, int] = (3, 3),
    center_weight_strength: float = 0.35,
    compute_hf: bool = True,
    fast_stage_a: bool = False,
) -> tuple[ClassicalFeatures, list[TileScore]]:
    """Compute classical features and tile scores in a single OpenCV pass."""
    h, w = rgb.shape[:2]
    rows, cols = grid
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    mean_luma, clip_low_pct, clip_high_pct, dynamic_range = _fast_exposure_stats(
        gray,
        need_dynamic_range=not fast_stage_a,
    )
    lap, grad_sq, grad_mag = compute_sharpness_maps(gray, compute_mag=not fast_stage_a)
    if fast_stage_a:
        _, std_lap = cv2.meanStdDev(lap)
        lap_var = float(std_lap[0, 0] ** 2)
        tenengrad = float(cv2.mean(grad_sq)[0])
        _, std_gray = cv2.meanStdDev(gray[::4, ::4])
        edge_density, edge_width, local_contrast = 0.0, 4.0, float(std_gray[0, 0])
        hf_ratio = 0.0
    else:
        assert grad_mag is not None
        lap_var, tenengrad, edge_density, edge_width, local_contrast = scalars_from_maps(
            gray, lap, grad_sq, grad_mag, full_detail=True
        )
        hf_ratio = _fft_hf_ratio(gray) if compute_hf else 0.0

    feats = ClassicalFeatures(
        laplacian_var=lap_var,
        tenengrad=tenengrad,
        edge_density=edge_density,
        edge_width=edge_width,
        hf_ratio=hf_ratio,
        local_contrast=local_contrast,
        clip_low_pct=clip_low_pct,
        clip_high_pct=clip_high_pct,
        mean_luma=mean_luma,
        dynamic_range=dynamic_range,
    )

    tiles: list[TileScore] = []
    cy_img, cx_img = h / 2.0, w / 2.0
    max_dist = np.hypot(cy_img, cx_img) + 1e-6

    for r in range(rows):
        y0 = int(round(r * h / rows))
        y1 = int(round((r + 1) * h / rows))
        for c in range(cols):
            x0 = int(round(c * w / cols))
            x1 = int(round((c + 1) * w / cols))
            t_gray = gray[y0:y1, x0:x1]
            if t_gray.size == 0:
                continue

            t_lap = lap[y0:y1, x0:x1]
            t_gsq = grad_sq[y0:y1, x0:x1]
            _, std_l = cv2.meanStdDev(t_lap)
            t_lap_var = float(std_l[0, 0] ** 2)
            t_ten = float(cv2.mean(t_gsq)[0])
            t_ed = float(np.mean(grad_mag[y0:y1, x0:x1] > 45.0)) if grad_mag is not None else 0.0
            _, std_g = cv2.meanStdDev(t_gray[::4, ::4])
            t_lc = float(std_g[0, 0])

            ty = (y0 + y1) / 2.0
            tx = (x0 + x1) / 2.0
            dist = np.hypot(ty - cy_img, tx - cx_img) / max_dist
            c_weight = float(1.0 - center_weight_strength * dist)

            salience = (
                np.log1p(t_lap_var) * 0.45
                + np.log1p(t_ten) * 0.35
                + (t_lc / 25.0) * 0.20
            ) * c_weight

            tiles.append(
                TileScore(
                    row=r,
                    col=c,
                    y0=y0,
                    y1=y1,
                    x0=x0,
                    x1=x1,
                    laplacian_var=t_lap_var,
                    tenengrad=t_ten,
                    edge_density=t_ed,
                    local_contrast=t_lc,
                    center_weight=c_weight,
                    salience_score=float(salience),
                )
            )

    return feats, tiles


def score_tiles(
    rgb: np.ndarray,
    grid: tuple[int, int] = (3, 3),
    center_weight_strength: float = 0.35,
) -> list[TileScore]:
    """Divide working-scale image into a grid and score sharpness/contrast per tile."""
    _, tiles = extract_features_and_tiles(
        rgb,
        grid=grid,
        center_weight_strength=center_weight_strength,
        compute_hf=False,
    )
    return tiles


def aggregate_tile_sharpness(
    tiles: list[TileScore],
    top_tile_ratio: float = 0.35,
) -> tuple[float, float]:
    """Aggregate top-percentile salient tiles to protect bokeh/shallow-DOF portraits.

    Returns (top_laplacian_var, top_tenengrad).
    """
    if not tiles:
        return 0.0, 0.0
    k = max(1, int(np.ceil(len(tiles) * np.clip(top_tile_ratio, 0.1, 1.0))))
    ranked = sorted(tiles, key=lambda t: t.salience_score, reverse=True)[:k]
    weights = np.array([max(1e-3, t.center_weight) for t in ranked], dtype=np.float64)
    weights /= np.sum(weights)
    top_lap = float(np.sum([w * t.laplacian_var for w, t in zip(weights, ranked)]))
    top_ten = float(np.sum([w * t.tenengrad for w, t in zip(weights, ranked)]))
    return top_lap, top_ten


def _crop_patch_centered(arr: np.ndarray, cy: int, cx: int, patch_size: int) -> np.ndarray:
    """Crop a patch_size x patch_size region centered at (cy, cx), padding if image is smaller."""
    h, w = arr.shape[:2]
    if h < patch_size or w < patch_size:
        pad_h = max(0, patch_size - h)
        pad_w = max(0, patch_size - w)
        arr = cv2.copyMakeBorder(
            arr,
            pad_h // 2,
            pad_h - pad_h // 2,
            pad_w // 2,
            pad_w - pad_w // 2,
            borderType=cv2.BORDER_REFLECT_101,
        )
        h, w = arr.shape[:2]
        cy += pad_h // 2
        cx += pad_w // 2

    half = patch_size // 2
    y0 = int(np.clip(cy - half, 0, h - patch_size))
    x0 = int(np.clip(cx - half, 0, w - patch_size))
    return arr[y0 : y0 + patch_size, x0 : x0 + patch_size]


def build_patch_tensor(rgb_patch: np.ndarray, edge_patch: np.ndarray) -> np.ndarray:
    """Convert RGB uint8 (H,W,3) and edge float32 (H,W) into normalized CHW float32 (4,H,W)."""
    rgb_f = rgb_patch.astype(np.float32) / 255.0
    rgb_norm = (rgb_f - RGB_MEAN) / RGB_STD
    edge_norm = ((edge_patch - EDGE_MEAN) / EDGE_STD)[..., None]
    combined = np.concatenate([rgb_norm, edge_norm], axis=-1)
    return np.ascontiguousarray(np.transpose(combined, (2, 0, 1)), dtype=np.float32)


def extract_model_patches(
    rgb: np.ndarray,
    tiles: list[TileScore],
    patch_size: int = 224,
    top_tile_ratio: float = 0.25,
    max_patches: int = 2,
) -> tuple[np.ndarray, list[float]]:
    """Extract normalized 4-channel patches from top salient tiles + center crop.

    Returns:
      patches: float32 array of shape (P, 4, patch_size, patch_size)
      weights: list of P positive weights summing to 1.0
    """
    h, w = rgb.shape[:2]

    selected_centers: list[tuple[int, int, float]] = []
    if tiles:
        k = max(1, min(max_patches, int(np.ceil(len(tiles) * top_tile_ratio))))
        ranked = sorted(tiles, key=lambda t: t.salience_score, reverse=True)[:k]
        for t in ranked:
            cy = (t.y0 + t.y1) // 2
            cx = (t.x0 + t.x1) // 2
            selected_centers.append((cy, cx, max(0.1, t.center_weight)))
    else:
        selected_centers.append((h // 2, w // 2, 1.0))

    center_y, center_x = h // 2, w // 2
    if len(selected_centers) < max_patches and all(
        abs(cy - center_y) > patch_size // 3 or abs(cx - center_x) > patch_size // 3
        for cy, cx, _ in selected_centers
    ):
        selected_centers.append((center_y, center_x, 0.8))

    patches: list[np.ndarray] = []
    weights: list[float] = []
    for cy, cx, wt in selected_centers[:max_patches]:
        rgb_p = _crop_patch_centered(rgb, cy, cx, patch_size)
        edge_p = compute_edge_channel(rgb_p)
        patches.append(build_patch_tensor(rgb_p, edge_p))
        weights.append(float(wt))

    w_sum = sum(weights) or 1.0
    norm_weights = [wt / w_sum for wt in weights]
    return np.stack(patches, axis=0), norm_weights
