"""Tests for decision rule engine and error-resilient cascade classification."""

from __future__ import annotations

from pathlib import Path

from photosort.cascade import classify_batch
from photosort.config import ThresholdsConfig, load_config
from photosort.decision import decide_bucket
from photosort.decode import DecodedImage
from photosort.scanner import ScannedFile


def test_decision_rules_all_buckets() -> None:
    t = ThresholdsConfig()

    assert decide_bucket((0.92, 0.06, 0.02), (0.95, 0.03, 0.02), t).bucket == "clear"
    assert decide_bucket((0.15, 0.78, 0.07), (0.95, 0.03, 0.02), t).bucket == "slightly_blurry"
    assert decide_bucket((0.02, 0.08, 0.90), (0.95, 0.03, 0.02), t).bucket == "blurry"
    assert decide_bucket((0.90, 0.08, 0.02), (0.04, 0.93, 0.03), t).bucket == "underexposed"
    assert decide_bucket((0.90, 0.08, 0.02), (0.04, 0.03, 0.93), t).bucket == "overexposed"
    assert decide_bucket((0.40, 0.35, 0.25), (0.90, 0.05, 0.05), t).bucket == "review"


def test_cascade_handles_decode_error_without_crashing() -> None:
    cfg = load_config()
    bad_sf = ScannedFile(
        image_id="bad1",
        path=Path("nonexistent.jpg"),
        relative_path=Path("nonexistent.jpg"),
        size_bytes=0,
        error="Corrupt JPEG",
    )
    decoded = [DecodedImage(scanned=bad_sf, rgb=None, error="Corrupt JPEG")]
    out = classify_batch(decoded, config=cfg, predictor=None)

    assert len(out) == 1
    assert out[0].decided_by == "error"
    assert out[0].decision is None
    assert out[0].error == "Corrupt JPEG"
