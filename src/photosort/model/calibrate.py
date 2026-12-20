"""Temperature scaling calibration and Expected Calibration Error (ECE)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(slots=True)
class CalibrationParams:
    """Calibrated softmax temperatures for sharpness and exposure heads."""

    sharp_temperature: float = 1.0
    exposure_temperature: float = 1.0
    ece_sharp_before: float | None = None
    ece_sharp_after: float | None = None
    ece_exposure_before: float | None = None
    ece_exposure_after: float | None = None

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "sharp_temperature": float(self.sharp_temperature),
            "exposure_temperature": float(self.exposure_temperature),
            "ece_sharp_before": self.ece_sharp_before,
            "ece_sharp_after": self.ece_sharp_after,
            "ece_exposure_before": self.ece_exposure_before,
            "ece_exposure_after": self.ece_exposure_after,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "CalibrationParams":
        if not path.is_file():
            return cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            sharp_temperature=float(data.get("sharp_temperature", 1.0)),
            exposure_temperature=float(data.get("exposure_temperature", 1.0)),
            ece_sharp_before=data.get("ece_sharp_before"),
            ece_sharp_after=data.get("ece_sharp_after"),
            ece_exposure_before=data.get("ece_exposure_before"),
            ece_exposure_after=data.get("ece_exposure_after"),
        )


def apply_temperature_softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable temperature-scaled softmax on (..., C) logits."""
    temp = max(1e-3, float(temperature))
    scaled = logits.astype(np.float64) / temp
    scaled -= np.max(scaled, axis=-1, keepdims=True)
    exp = np.exp(scaled)
    return (exp / np.sum(exp, axis=-1, keepdims=True)).astype(np.float32)


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error (ECE) for multi-class probabilities."""
    if len(labels) == 0:
        return 0.0
    confidences = np.max(probs, axis=-1)
    preds = np.argmax(probs, axis=-1)
    accuracies = (preds == labels).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(labels))
    for i in range(n_bins):
        low, high = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        count = int(np.sum(mask))
        if count > 0:
            bin_acc = float(np.mean(accuracies[mask]))
            bin_conf = float(np.mean(confidences[mask]))
            ece += (count / n) * abs(bin_acc - bin_conf)
    return float(ece)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Optimize scalar temperature T > 0 to minimize NLL on validation logits."""
    import torch
    import torch.nn as nn

    if len(labels) == 0:
        return 1.0

    logits_t = torch.tensor(logits, dtype=torch.float32)
    labels_t = torch.tensor(labels, dtype=torch.long)
    log_temp = nn.Parameter(torch.zeros(1, dtype=torch.float32))
    nll = nn.CrossEntropyLoss()
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=60)

    def _closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.35, max=5.0)
        loss = nll(logits_t / temp, labels_t)
        loss.backward()
        return loss

    optimizer.step(_closure)
    with torch.no_grad():
        best_temp = float(torch.exp(log_temp).clamp(min=0.35, max=5.0).item())
    return best_temp
