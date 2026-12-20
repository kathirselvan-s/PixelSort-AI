"""Integration tests for scanner, router (dry-run/copy/move/undo/resume), and CLI."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
from typer.testing import CliRunner

from photosort.cli import app
from photosort.config import load_config
from photosort.pipeline import run_pipeline
from photosort.router import undo_from_manifest
from training.synth_degrade import (
    apply_exposure_degradation,
    apply_sharpness_degradation,
    generate_rich_sharp_image,
)

runner = CliRunner()


def _create_sample_shoot(shoot_dir: Path) -> dict[str, Path]:
    shoot_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(101)
    base = generate_rich_sharp_image(rng, width=640, height=480, with_bokeh=False)

    paths = {
        "sharp": shoot_dir / "img_sharp.jpg",
        "blurry": shoot_dir / "img_blurry.jpg",
        "under": shoot_dir / "img_under.jpg",
        "over": shoot_dir / "img_over.jpg",
    }
    cv2.imwrite(str(paths["sharp"]), cv2.cvtColor(base, cv2.COLOR_RGB2BGR))
    blur_img = cv2.GaussianBlur(base, (0, 0), sigmaX=4.5)
    cv2.imwrite(str(paths["blurry"]), cv2.cvtColor(blur_img, cv2.COLOR_RGB2BGR))
    under_img = apply_exposure_degradation(base, 1, rng)
    cv2.imwrite(str(paths["under"]), cv2.cvtColor(under_img, cv2.COLOR_RGB2BGR))
    over_img = apply_exposure_degradation(base, 2, rng)
    cv2.imwrite(str(paths["over"]), cv2.cvtColor(over_img, cv2.COLOR_RGB2BGR))

    # Add a corrupt file to verify resilience
    (shoot_dir / "corrupt.jpg").write_bytes(b"not-a-valid-jpeg")
    return paths


def test_pipeline_dry_run_copy_resume_and_undo(tmp_path: Path) -> None:
    shoot_dir = tmp_path / "shoot"
    out_dir = tmp_path / "sorted"
    _create_sample_shoot(shoot_dir)

    # 1. Dry-run should write reports without creating sorted image files
    cfg_dry = load_config(overrides={"mode": "copy", "dry_run": True})
    res_dry = run_pipeline(shoot_dir, out_dir, cfg_dry, classical_only=True)
    assert res_dry.summary["total_images"] == 5
    assert res_dry.summary["bucket_counts"].get("error", 0) == 1
    assert (out_dir / "report.csv").is_file()
    assert (out_dir / "report.json").is_file()
    assert (out_dir / "run_summary.txt").is_file()
    assert not (out_dir / "01_clear" / "img_sharp.jpg").exists()

    # 2. Real copy run
    cfg_copy = load_config(overrides={"mode": "copy", "dry_run": False})
    res_copy = run_pipeline(shoot_dir, out_dir, cfg_copy, classical_only=True)
    assert res_copy.summary["bucket_counts"].get("clear", 0) >= 1
    assert (out_dir / "01_clear" / "img_sharp.jpg").is_file()
    assert (out_dir / "03_defects" / "blurry" / "img_blurry.jpg").is_file()
    assert (out_dir / "03_defects" / "underexposed" / "img_under.jpg").is_file()
    assert (out_dir / "03_defects" / "overexposed" / "img_over.jpg").is_file()

    # 3. Resume should skip already-processed non-error hashes
    cfg_resume = load_config(overrides={"mode": "copy", "resume": True})
    res_resume = run_pipeline(shoot_dir, out_dir, cfg_resume, classical_only=True)
    assert res_resume.summary["total_images"] == 1  # only the failed corrupt.jpg remains

    # 4. Undo on a clean copy run removes all copied artifacts cleanly
    out_dir_undo = tmp_path / "sorted_undo"
    run_pipeline(shoot_dir, out_dir_undo, cfg_copy, classical_only=True)
    stats = undo_from_manifest(out_dir_undo / "report.json", dry_run=False)
    assert stats["removed"] == 4
    assert not (out_dir_undo / "01_clear" / "img_sharp.jpg").exists()
    # Originals untouched
    assert (shoot_dir / "img_sharp.jpg").is_file()


def test_cli_commands_end_to_end(tmp_path: Path) -> None:
    shoot_dir = tmp_path / "cli_shoot"
    out_dir = tmp_path / "cli_out"
    paths = _create_sample_shoot(shoot_dir)

    res = runner.invoke(
        app,
        [
            "run",
            "--input",
            str(shoot_dir),
            "--output",
            str(out_dir),
            "--mode",
            "copy",
            "--classical-only",
        ],
    )
    assert res.exit_code == 0, res.output
    assert (out_dir / "report.json").is_file()

    res_exp = runner.invoke(app, ["explain", str(paths["sharp"]), "--classical-only"])
    assert res_exp.exit_code == 0, res_exp.output
    assert "Per-Tile Sharpness Heatmap" in res_exp.output

    gold_csv = tmp_path / "gold.csv"
    with gold_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "bucket"])
        w.writerow([str(paths["sharp"]), "clear"])
        w.writerow([str(paths["blurry"]), "blurry"])
        w.writerow([str(paths["under"]), "underexposed"])
        w.writerow([str(paths["over"]), "overexposed"])

    res_eval = runner.invoke(app, ["eval", "--gold", str(gold_csv), "--classical-only"])
    assert res_eval.exit_code == 0, res_eval.output
    assert "Macro-F1:" in res_eval.output
