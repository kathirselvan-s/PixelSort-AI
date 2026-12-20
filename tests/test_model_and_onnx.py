"""Unit tests for HybridPhotoQualityNet variants, ordinal loss, and calibration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from photosort.model.calibrate import (
    CalibrationParams,
    apply_temperature_softmax,
    compute_ece,
)
from photosort.model.net import HybridPhotoQualityNet, OrdinalSharpnessLoss


def test_model_variants_forward_shapes() -> None:
    patch = torch.randn(3, 4, 224, 224)
    scalars = torch.randn(3, 10)

    for use_edge, use_fusion in [(False, False), (True, False), (True, True)]:
        net = HybridPhotoQualityNet(
            use_edge_channel=use_edge,
            use_late_fusion=use_fusion,
            pretrained=False,
        )
        s_log, e_log = net(patch, scalars)
        assert s_log.shape == (3, 3)
        assert e_log.shape == (3, 3)


def test_ordinal_loss_and_calibration_roundtrip(tmp_path: Path) -> None:
    loss_fn = OrdinalSharpnessLoss()
    logits = torch.tensor([[3.0, 0.5, -2.0], [-2.0, 0.2, 3.0]], dtype=torch.float32)
    targets = torch.tensor([0, 2], dtype=torch.long)
    loss = loss_fn(logits, targets)
    assert float(loss.item()) > 0.0

    probs = apply_temperature_softmax(logits.numpy(), temperature=1.2)
    assert np.allclose(probs.sum(axis=-1), 1.0, atol=1e-5)
    ece = compute_ece(probs, targets.numpy())
    assert 0.0 <= ece <= 1.0

    cal_path = tmp_path / "calibration.json"
    cal = CalibrationParams(sharp_temperature=1.35, exposure_temperature=1.10)
    cal.save(cal_path)
    loaded = CalibrationParams.load(cal_path)
    assert np.isclose(loaded.sharp_temperature, 1.35)
    assert np.isclose(loaded.exposure_temperature, 1.10)
