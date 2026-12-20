"""Stage A (parallel classical metrics) + Stage B (batched ONNX CNN) cascade classifier."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Literal

import numpy as np

from photosort.config import PhotoSortConfig, ThresholdsConfig
from photosort.decision import DecisionResult, decide_bucket
from photosort.decode import DecodedImage
from photosort.features import ClassicalFeatures, _fft_hf_ratio
from photosort.model.infer_onnx import OnnxPhotoSortPredictor
from photosort.tiling import (
    TileScore,
    aggregate_tile_sharpness,
    extract_features_and_tiles,
    extract_model_patches,
)


@dataclass(slots=True)
class ImageClassification:
    """Complete Stage A/B analysis record for one image."""

    image_id: str
    path: str
    decided_by: Literal["stage_a", "stage_b", "error"]
    decision: DecisionResult | None
    features: ClassicalFeatures | None
    tiles: list[TileScore]
    error: str | None = None


def _stage_a_sharpness_probs(
    top_lap: float,
    top_ten: float,
    t: ThresholdsConfig,
) -> tuple[tuple[float, float, float] | None, tuple[float, float, float]]:
    """Return (confident_probs_or_None, fallback_soft_probs) from classical tile sharpness."""
    if top_lap >= t.stage_a_sharp_laplacian_min and top_ten >= t.stage_a_sharp_tenengrad_min:
        margin = min(
            1.0,
            (top_lap - t.stage_a_sharp_laplacian_min)
            / max(50.0, t.stage_a_sharp_laplacian_min),
        )
        p_sharp = 0.84 + 0.14 * margin
        p_soft = 1.0 - p_sharp - 0.01
        return (p_sharp, p_soft, 0.01), (p_sharp, p_soft, 0.01)

    if top_lap <= t.stage_a_blurry_laplacian_max and top_ten <= t.stage_a_blurry_tenengrad_max:
        p_blurry = 0.90
        return (0.02, 0.08, p_blurry), (0.02, 0.08, p_blurry)

    lap_norm = np.clip(
        (np.log1p(top_lap) - np.log1p(t.stage_a_blurry_laplacian_max))
        / max(
            1e-3,
            np.log1p(t.stage_a_sharp_laplacian_min)
            - np.log1p(t.stage_a_blurry_laplacian_max),
        ),
        0.0,
        1.0,
    )
    p_sharp = float(max(0.05, lap_norm * 0.75))
    p_blurry = float(max(0.05, (1.0 - lap_norm) * 0.75))
    p_soft = float(max(0.10, 1.0 - p_sharp - p_blurry))
    total = p_sharp + p_soft + p_blurry
    return None, (p_sharp / total, p_soft / total, p_blurry / total)


def _stage_a_exposure_probs(
    feats: ClassicalFeatures,
    t: ThresholdsConfig,
) -> tuple[tuple[float, float, float] | None, tuple[float, float, float]]:
    """Return (confident_probs_or_None, fallback_probs) from classical exposure metrics."""
    if (
        feats.clip_low_pct >= t.under_clip_pct
        or feats.mean_luma <= t.stage_a_under_mean_luma_max
    ):
        probs = (0.03, 0.95, 0.02)
        return probs, probs

    if (
        feats.clip_high_pct >= t.over_clip_pct
        or feats.mean_luma >= t.stage_a_over_mean_luma_min
    ):
        probs = (0.03, 0.02, 0.95)
        return probs, probs

    if (
        feats.clip_low_pct <= t.stage_a_exposure_ok_clip_max
        and feats.clip_high_pct <= t.stage_a_exposure_ok_clip_max
        and 60.0 <= feats.mean_luma <= 205.0
    ):
        probs = (0.94, 0.03, 0.03)
        return probs, probs

    p_under = float(np.clip(feats.clip_low_pct * 2.0, 0.05, 0.8))
    p_over = float(np.clip(feats.clip_high_pct * 2.0, 0.05, 0.8))
    p_ok = float(max(0.1, 1.0 - p_under - p_over))
    tot = p_ok + p_under + p_over
    return None, (p_ok / tot, p_under / tot, p_over / tot)


@dataclass(slots=True)
class _StageAPrep:
    idx: int
    classification: ImageClassification | None
    patches: np.ndarray | None = None
    weights: list[float] | None = None
    feat_vec: np.ndarray | None = None
    feats: ClassicalFeatures | None = None
    tiles: list[TileScore] | None = None


def _prepare_stage_a_one(
    idx: int,
    item: DecodedImage,
    config: PhotoSortConfig,
    has_predictor: bool,
    precomputed: tuple[ClassicalFeatures, list[TileScore]] | None = None,
) -> _StageAPrep:
    if item.error is not None or item.rgb is None:
        return _StageAPrep(
            idx=idx,
            classification=ImageClassification(
                image_id=item.scanned.image_id,
                path=str(item.scanned.path),
                decided_by="error",
                decision=None,
                features=None,
                tiles=[],
                error=item.error or "Unknown decode failure",
            ),
        )

    t = config.thresholds
    if precomputed is not None:
        feats, tiles = precomputed
    else:
        feats, tiles = extract_features_and_tiles(
            item.rgb,
            grid=config.tiles,
            center_weight_strength=config.center_weight,
            compute_hf=False,
            fast_stage_a=True,
        )
    top_lap, top_ten = aggregate_tile_sharpness(tiles, top_tile_ratio=config.top_tile_ratio)

    conf_sharp, fallback_sharp = _stage_a_sharpness_probs(top_lap, top_ten, t)
    conf_exp, fallback_exp = _stage_a_exposure_probs(feats, t)

    is_exposure_defect = conf_exp is not None and conf_exp[0] < 0.5
    can_short_circuit = config.enable_cascade and (
        (conf_sharp is not None and conf_exp is not None) or is_exposure_defect
    )
    if can_short_circuit or not has_predictor:
        sp = conf_sharp if conf_sharp is not None else fallback_sharp
        ep = conf_exp if conf_exp is not None else fallback_exp
        decision = decide_bucket(sp, ep, t)
        return _StageAPrep(
            idx=idx,
            classification=ImageClassification(
                image_id=item.scanned.image_id,
                path=str(item.scanned.path),
                decided_by="stage_a",
                decision=decision,
                features=feats,
                tiles=tiles,
            ),
        )

    # Only compute lightweight FFT HF-ratio (and missing CPU scalars if precomputed is None)
    import cv2

    if precomputed is None:
        from photosort.features import extract_classical_features

        feats = extract_classical_features(item.rgb, compute_hf=True)
    else:
        gray = cv2.cvtColor(item.rgb, cv2.COLOR_RGB2GRAY)
        feats.hf_ratio = _fft_hf_ratio(gray)
    patches, weights = extract_model_patches(
        item.rgb,
        tiles=tiles,
        patch_size=config.patch_size,
        top_tile_ratio=config.top_tile_ratio,
        max_patches=2,
    )
    return _StageAPrep(
        idx=idx,
        classification=None,
        patches=patches,
        weights=weights,
        feat_vec=feats.to_vector(),
        feats=feats,
        tiles=tiles,
    )


def classify_batch(
    decoded_images: list[DecodedImage],
    config: PhotoSortConfig,
    predictor: OnnxPhotoSortPredictor | None = None,
) -> list[ImageClassification]:
    """Run parallel Stage A classical cascade and batched Stage B ONNX CNN."""
    if not decoded_images:
        return []

    has_predictor = predictor is not None
    gpu_precomputed: dict[int, tuple[ClassicalFeatures, list[TileScore]]] = {}
    if predictor is not None and predictor.using_gpu and len(decoded_images) > 4:
        import torch

        if torch.cuda.is_available():
            from photosort.gpu_stage_a import compute_stage_a_gpu_batch

            gpu_precomputed = compute_stage_a_gpu_batch(
                decoded_images,
                grid=config.tiles,
                center_weight_strength=config.center_weight,
            )

    workers = config.resolved_workers()
    if workers > 1 and len(decoded_images) > 4:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            preps = list(
                pool.map(
                    lambda args: _prepare_stage_a_one(
                        args[0],
                        args[1],
                        config,
                        has_predictor,
                        gpu_precomputed.get(args[0]),
                    ),
                    enumerate(decoded_images),
                )
            )
    else:
        preps = [
            _prepare_stage_a_one(i, item, config, has_predictor, gpu_precomputed.get(i))
            for i, item in enumerate(decoded_images)
        ]

    results: list[ImageClassification | None] = [None] * len(decoded_images)
    stage_b_preps: list[_StageAPrep] = []
    stage_b_patches: list[np.ndarray] = []
    stage_b_scalars: list[np.ndarray] = []
    stage_b_slices: list[tuple[int, int]] = []

    for prep in preps:
        if prep.classification is not None:
            results[prep.idx] = prep.classification
            continue
        assert prep.patches is not None and prep.feat_vec is not None
        num_p = prep.patches.shape[0]
        start_p = len(stage_b_patches)
        for p_i in range(num_p):
            stage_b_patches.append(prep.patches[p_i])
            stage_b_scalars.append(prep.feat_vec)
        stage_b_preps.append(prep)
        stage_b_slices.append((start_p, start_p + num_p))

    if stage_b_preps and predictor is not None:
        all_patches = np.stack(stage_b_patches, axis=0)
        all_scalars = np.stack(stage_b_scalars, axis=0)
        s_probs_all, e_probs_all = predictor.predict_probs(all_patches, all_scalars)
        t = config.thresholds

        for prep, (start_p, end_p) in zip(stage_b_preps, stage_b_slices):
            assert prep.weights is not None and prep.feats is not None and prep.tiles is not None
            w_arr = np.array(prep.weights, dtype=np.float32)[:, None]

            img_s_probs = np.sum(s_probs_all[start_p:end_p] * w_arr, axis=0)
            img_e_probs = np.sum(e_probs_all[start_p:end_p] * w_arr, axis=0)
            img_s_probs /= float(np.sum(img_s_probs)) + 1e-8
            img_e_probs /= float(np.sum(img_e_probs)) + 1e-8

            decision = decide_bucket(
                (float(img_s_probs[0]), float(img_s_probs[1]), float(img_s_probs[2])),
                (float(img_e_probs[0]), float(img_e_probs[1]), float(img_e_probs[2])),
                t,
            )
            item = decoded_images[prep.idx]
            results[prep.idx] = ImageClassification(
                image_id=item.scanned.image_id,
                path=str(item.scanned.path),
                decided_by="stage_b",
                decision=decision,
                features=prep.feats,
                tiles=prep.tiles,
            )

    return [r for r in results if r is not None]
