"""Run ablation and end-to-end cascade evaluations on held-out test split."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

import photosort  # noqa: F401
from photosort.cascade import classify_batch
from photosort.config import load_config
from photosort.decode import decode_batch
from photosort.model.infer_onnx import OnnxPhotoSortPredictor
from photosort.scanner import ScannedFile


def evaluate_configuration(
    gold_csv: Path,
    model_path: Path | None,
    calibration_path: Path | None,
    classical_only: bool,
    enable_cascade: bool,
    device: str = "auto",
) -> dict:
    cfg = load_config(
        overrides={
            "device": device,
            "enable_cascade": enable_cascade,
        }
    )
    predictor = None
    if not classical_only and model_path is not None and model_path.is_file():
        predictor = OnnxPhotoSortPredictor(
            model_path=model_path,
            device=device,
            calibration_path=calibration_path if calibration_path and calibration_path.is_file() else None,
            batch_size=cfg.batch_size,
        )

    base_dir = gold_csv.parent
    scanned: list[ScannedFile] = []
    y_true: list[str] = []
    with gold_csv.open("r", encoding="utf-8") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            raw_p = Path(row["path"])
            img_p = raw_p if raw_p.is_absolute() else (base_dir / raw_p)
            scanned.append(
                ScannedFile(
                    image_id=f"test_{idx}",
                    path=img_p,
                    relative_path=Path(img_p.name),
                    size_bytes=img_p.stat().st_size if img_p.is_file() else 0,
                )
            )
            y_true.append(row["bucket"].strip())

    t0 = time.perf_counter()
    decoded = decode_batch(scanned, target_long_side=cfg.image_size, workers=cfg.resolved_workers())
    decode_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    preds = classify_batch(decoded, config=cfg, predictor=predictor)
    classify_s = time.perf_counter() - t1

    y_pred = [p.decision.bucket if p.decision else "error" for p in preds]
    stage_a_n = sum(1 for p in preds if p.decided_by == "stage_a")
    stage_b_n = sum(1 for p in preds if p.decided_by == "stage_b")

    labels = sorted(set(y_true))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))

    defects = {"blurry", "overexposed", "underexposed"}
    clear_total = sum(1 for t in y_true if t == "clear")
    keeper_loss = sum(1 for t, p in zip(y_true, y_pred) if t == "clear" and p in defects)
    blur_total = sum(1 for t in y_true if t == "blurry")
    blur_leak = sum(1 for t, p in zip(y_true, y_pred) if t == "blurry" and p == "clear")
    review_n = sum(1 for p in y_pred if p == "review")

    total_n = max(1, len(y_true))
    analysis_s = decode_s + classify_s
    return {
        "samples": len(y_true),
        "macro_f1": round(macro_f1, 4),
        "keeper_loss_rate": round(keeper_loss / max(1, clear_total), 4),
        "heavy_blur_leakage": round(blur_leak / max(1, blur_total), 4),
        "needs_review_rate": round(review_n / total_n, 4),
        "stage_a_pct": round(stage_a_n / total_n, 4),
        "stage_b_pct": round(stage_b_n / total_n, 4),
        "decode_s": round(decode_s, 3),
        "classify_s": round(classify_s, 3),
        "analysis_s": round(analysis_s, 3),
        "img_per_sec": round(total_n / max(1e-6, analysis_s), 2),
        "providers": predictor.active_providers if predictor else ["classical_only"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PhotoSort ablation & cascade evaluation.")
    parser.add_argument("--gold", type=Path, default=Path("data/synth/gold_test.csv"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    results: dict[str, dict] = {}
    results["classical_baseline"] = evaluate_configuration(
        gold_csv=args.gold,
        model_path=None,
        calibration_path=None,
        classical_only=True,
        enable_cascade=True,
        device=args.device,
    )

    for variant in ["rgb_only", "rgb_edge", "hybrid"]:
        onnx_p = args.artifacts_dir / f"photosort_{variant}.onnx"
        cal_p = args.artifacts_dir / (
            "calibration.json" if variant == "hybrid" else f"calibration_{variant}.json"
        )
        if onnx_p.is_file():
            results[f"{variant}_cnn_everywhere"] = evaluate_configuration(
                gold_csv=args.gold,
                model_path=onnx_p,
                calibration_path=cal_p,
                classical_only=False,
                enable_cascade=False,
                device=args.device,
            )
            if variant == "hybrid":
                results["hybrid_cascade"] = evaluate_configuration(
                    gold_csv=args.gold,
                    model_path=onnx_p,
                    calibration_path=cal_p,
                    classical_only=False,
                    enable_cascade=True,
                    device=args.device,
                )

    out_path = args.artifacts_dir / "eval_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
