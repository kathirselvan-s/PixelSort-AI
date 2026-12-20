"""Tests for classical sharpness/exposure features and bokeh-safe tile aggregation."""

from __future__ import annotations

import cv2
import numpy as np

from photosort.features import compute_edge_channel, extract_classical_features
from photosort.tiling import aggregate_tile_sharpness, extract_model_patches, score_tiles
from training.synth_degrade import (
    apply_exposure_degradation,
    apply_sharpness_degradation,
    generate_rich_sharp_image,
)


def test_sharp_vs_blurred_features() -> None:
    rng = np.random.default_rng(123)
    sharp = generate_rich_sharp_image(rng, width=640, height=480, with_bokeh=False)
    blurred = apply_sharpness_degradation(sharp, sharp_label=2, rng=rng)

    f_sharp = extract_classical_features(sharp)
    f_blur = extract_classical_features(blurred)

    assert f_sharp.laplacian_var > f_blur.laplacian_var * 3.0
    assert f_sharp.tenengrad > f_blur.tenengrad * 2.5
    assert f_sharp.to_vector().shape == (10,)
    assert f_sharp.to_vector().dtype == np.float32


def test_exposure_clipping_features() -> None:
    rng = np.random.default_rng(456)
    base = generate_rich_sharp_image(rng, width=512, height=384, with_bokeh=False)
    under = apply_exposure_degradation(base, exp_label=1, rng=rng)
    over = apply_exposure_degradation(base, exp_label=2, rng=rng)

    f_under = extract_classical_features(under)
    f_over = extract_classical_features(over)

    assert f_under.mean_luma < 75.0
    assert f_under.clip_low_pct > f_over.clip_low_pct
    assert f_over.mean_luma > 180.0
    assert f_over.clip_high_pct > f_under.clip_high_pct


def test_bokeh_portrait_tile_aggregation_and_patches() -> None:
    rng = np.random.default_rng(789)
    bokeh = generate_rich_sharp_image(rng, width=768, height=576, with_bokeh=True)
    tiles = score_tiles(bokeh, grid=(3, 3), center_weight_strength=0.35)
    top_lap, top_ten = aggregate_tile_sharpness(tiles, top_tile_ratio=0.35)
    global_lap = extract_classical_features(bokeh).laplacian_var

    # Top-percentile center-weighted tile metric should exceed global blurred-background average
    assert top_lap >= global_lap * 0.9
    assert top_ten > 0.0

    edge = compute_edge_channel(bokeh)
    assert edge.shape == bokeh.shape[:2]
    assert 0.0 <= float(edge.min()) <= float(edge.max()) <= 1.0

    patches, weights = extract_model_patches(bokeh, tiles=tiles, patch_size=224, max_patches=4)
    assert patches.ndim == 4
    assert patches.shape[1:] == (4, 224, 224)
    assert patches.dtype == np.float32
    assert np.isclose(sum(weights), 1.0, atol=1e-5)
