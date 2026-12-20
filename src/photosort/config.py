"""Configuration models and YAML preset loader for PhotoSort."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CONFIG_DIR = REPO_ROOT / "configs"


class ThresholdsConfig(BaseModel):
    """Thresholds for Stage A cascade and Stage B / decision engine."""

    stage_a_sharp_laplacian_min: float = 750.0
    stage_a_sharp_tenengrad_min: float = 1400.0
    stage_a_blurry_laplacian_max: float = 25.0
    stage_a_blurry_tenengrad_max: float = 90.0
    stage_a_exposure_ok_clip_max: float = 0.05
    stage_a_under_mean_luma_max: float = 42.0
    stage_a_over_mean_luma_min: float = 225.0
    under_clip_pct: float = 0.25
    over_clip_pct: float = 0.20

    sharp_min: float = 0.70
    slight_min: float = 0.40
    confidence_min: float = 0.60


class PhotoSortConfig(BaseModel):
    """Top-level pipeline configuration."""

    preset: Literal["strict", "balanced", "lenient"] = "balanced"
    mode: Literal["copy", "link", "move"] = "link"
    workers: int | Literal["auto"] = "auto"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    image_size: int = 1024
    tiles: tuple[int, int] = (3, 3)
    patch_size: int = 224
    top_tile_ratio: float = 0.35
    center_weight: float = 0.35
    batch_size: int = 64
    model_path: str = "artifacts/photosort_hybrid.onnx"
    model_version: str = "v0.1.0"
    calibration_path: str = "artifacts/calibration.json"
    enable_cascade: bool = True
    resume: bool = False
    dry_run: bool = False
    recursive: bool = False
    thresholds: ThresholdsConfig = Field(default_factory=ThresholdsConfig)

    def resolved_workers(self) -> int:
        if self.workers == "auto":
            import os

            return max(2, min(12, os.cpu_count() or 4))
        return max(1, int(self.workers))

    def resolved_model_path(self) -> Path:
        p = Path(self.model_path)
        return p if p.is_absolute() else (REPO_ROOT / p)

    def resolved_calibration_path(self) -> Path:
        p = Path(self.calibration_path)
        return p if p.is_absolute() else (REPO_ROOT / p)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def load_config(
    preset: str | None = None,
    config_path: Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> PhotoSortConfig:
    """Load default config, layer preset/custom YAML, and apply CLI overrides."""
    data: dict[str, Any] = {}
    default_yaml = DEFAULT_CONFIG_DIR / "default.yaml"
    if default_yaml.is_file():
        with default_yaml.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

    chosen_preset = preset or data.get("preset", "balanced")
    if chosen_preset in {"strict", "lenient"}:
        preset_yaml = DEFAULT_CONFIG_DIR / f"{chosen_preset}.yaml"
        if preset_yaml.is_file():
            with preset_yaml.open("r", encoding="utf-8") as f:
                preset_data = yaml.safe_load(f) or {}
            data = _deep_merge(data, preset_data)

    if config_path is not None:
        if not config_path.is_file():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        with config_path.open("r", encoding="utf-8") as f:
            custom_data = yaml.safe_load(f) or {}
        data = _deep_merge(data, custom_data)

    if overrides:
        clean_overrides = {k: v for k, v in overrides.items() if v is not None}
        data = _deep_merge(data, clean_overrides)

    return PhotoSortConfig(**data)
