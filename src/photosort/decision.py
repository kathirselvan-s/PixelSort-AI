"""Rule-based decision engine mapping sharpness, exposure, and confidence to buckets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from photosort.config import ThresholdsConfig

BucketName = Literal[
    "clear",
    "slightly_blurry",
    "blurry",
    "overexposed",
    "underexposed",
    "review",
    "error",
]
SharpnessClass = Literal["sharp", "soft", "blurry"]
ExposureClass = Literal["ok", "under", "over"]

BUCKET_SUBDIRS: dict[str, str] = {
    "clear": "01_clear",
    "slightly_blurry": "02_slightly_blurry",
    "blurry": "03_defects/blurry",
    "overexposed": "03_defects/overexposed",
    "underexposed": "03_defects/underexposed",
    "review": "04_needs_review",
}


@dataclass(slots=True)
class DecisionResult:
    """Final image-level classification and routing decision."""

    bucket: BucketName
    sharpness_class: SharpnessClass
    sharpness_score: float
    exposure_class: ExposureClass
    confidence: float
    reason: str


def bucket_relative_dir(bucket: BucketName) -> Path:
    """Return destination subdirectory relative to output root."""
    rel = BUCKET_SUBDIRS.get(bucket)
    if rel is None:
        return Path("04_needs_review")
    return Path(rel)


def decide_bucket(
    sharp_probs: tuple[float, float, float],
    exp_probs: tuple[float, float, float],
    thresholds: ThresholdsConfig,
) -> DecisionResult:
    """Map calibrated (sharp, soft, blurry) and (ok, under, over) probabilities to a bucket."""
    p_sharp, p_soft, p_blurry = sharp_probs
    p_ok, p_under, p_over = exp_probs

    # Continuous sharpness score in [0, 1]
    sharpness_score = float(max(0.0, min(1.0, p_sharp + 0.5 * p_soft)))

    # Determine sharpness class via calibrated thresholds & argmax
    if sharpness_score >= thresholds.sharp_min and p_sharp >= p_blurry:
        sharpness_class: SharpnessClass = "sharp"
    elif sharpness_score >= thresholds.slight_min and p_blurry < max(p_sharp, p_soft):
        sharpness_class = "soft"
    else:
        sharpness_class = "blurry"

    # Determine exposure class
    exp_idx = 0 if p_ok >= p_under and p_ok >= p_over else (1 if p_under >= p_over else 2)
    exposure_class: ExposureClass = ("ok", "under", "over")[exp_idx]  # type: ignore[assignment]

    sharp_conf = max(p_sharp, p_soft, p_blurry)
    exp_conf = max(p_ok, p_under, p_over)

    # Strong exposure defects don't depend on sharpness certainty (dark/blown areas have weak edges)
    if exposure_class == "under" and exp_conf >= thresholds.confidence_min:
        return DecisionResult(
            bucket="underexposed",
            sharpness_class=sharpness_class,
            sharpness_score=sharpness_score,
            exposure_class=exposure_class,
            confidence=float(exp_conf),
            reason=f"Underexposed (p_under={p_under:.2f})",
        )

    if exposure_class == "over" and exp_conf >= thresholds.confidence_min:
        return DecisionResult(
            bucket="overexposed",
            sharpness_class=sharpness_class,
            sharpness_score=sharpness_score,
            exposure_class=exposure_class,
            confidence=float(exp_conf),
            reason=f"Overexposed (p_over={p_over:.2f})",
        )

    confidence = float(min(sharp_conf, exp_conf))

    if confidence < thresholds.confidence_min:
        return DecisionResult(
            bucket="review",
            sharpness_class=sharpness_class,
            sharpness_score=sharpness_score,
            exposure_class=exposure_class,
            confidence=confidence,
            reason=f"Low confidence ({confidence:.2f} < {thresholds.confidence_min:.2f})",
        )

    if sharpness_class == "blurry":
        return DecisionResult(
            bucket="blurry",
            sharpness_class=sharpness_class,
            sharpness_score=sharpness_score,
            exposure_class=exposure_class,
            confidence=confidence,
            reason=f"Blurry (score={sharpness_score:.2f} < {thresholds.slight_min:.2f})",
        )

    if sharpness_class == "soft":
        return DecisionResult(
            bucket="slightly_blurry",
            sharpness_class=sharpness_class,
            sharpness_score=sharpness_score,
            exposure_class=exposure_class,
            confidence=confidence,
            reason=f"Slightly soft (score={sharpness_score:.2f})",
        )

    return DecisionResult(
        bucket="clear",
        sharpness_class=sharpness_class,
        sharpness_score=sharpness_score,
        exposure_class=exposure_class,
        confidence=confidence,
        reason=f"Sharp and well-exposed (score={sharpness_score:.2f})",
    )
