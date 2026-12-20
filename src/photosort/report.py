"""Report generation: report.csv, report.json, and run_summary.txt."""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from photosort.config import PhotoSortConfig
from photosort.router import RoutedRecord

CSV_COLUMNS = [
    "image_id",
    "path",
    "dest_path",
    "bucket",
    "sharpness_class",
    "sharpness_score",
    "exposure_class",
    "confidence",
    "decided_by",
    "laplacian_var",
    "tenengrad",
    "edge_density",
    "hf_ratio",
    "clip_low_pct",
    "clip_high_pct",
    "error",
    "model_version",
]


@dataclass(slots=True)
class RunTimings:
    """Stage-level timing breakdown in seconds."""

    scan_s: float = 0.0
    decode_s: float = 0.0
    classify_s: float = 0.0
    route_s: float = 0.0
    total_s: float = 0.0

    @property
    def analysis_s(self) -> float:
        return self.scan_s + self.decode_s + self.classify_s


def _record_to_row(rec: RoutedRecord, model_version: str) -> dict[str, Any]:
    cls = rec.classification
    dec = cls.decision
    feats = cls.features
    return {
        "image_id": cls.image_id,
        "path": cls.path,
        "dest_path": rec.dest_path,
        "bucket": dec.bucket if dec else "error",
        "sharpness_class": dec.sharpness_class if dec else "",
        "sharpness_score": round(dec.sharpness_score, 4) if dec else "",
        "exposure_class": dec.exposure_class if dec else "",
        "confidence": round(dec.confidence, 4) if dec else "",
        "decided_by": cls.decided_by,
        "laplacian_var": round(feats.laplacian_var, 4) if feats else "",
        "tenengrad": round(feats.tenengrad, 4) if feats else "",
        "edge_density": round(feats.edge_density, 4) if feats else "",
        "hf_ratio": round(feats.hf_ratio, 4) if feats else "",
        "clip_low_pct": round(feats.clip_low_pct, 4) if feats else "",
        "clip_high_pct": round(feats.clip_high_pct, 4) if feats else "",
        "error": cls.error,
        "model_version": model_version,
        "action_taken": rec.action_taken,
        "reason": dec.reason if dec else (cls.error or "error"),
    }


def write_reports(
    records: list[RoutedRecord],
    input_dir: Path,
    output_dir: Path,
    config: PhotoSortConfig,
    timings: RunTimings,
    providers: list[str] | None = None,
) -> dict[str, Any]:
    """Write report.csv, report.json, and run_summary.txt, and return summary dict."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [_record_to_row(r, config.model_version) for r in records]

    bucket_counts = Counter(r["bucket"] for r in rows)
    stage_counts = Counter(r["decided_by"] for r in rows)
    total = len(rows)
    analysis_ips = (total / timings.analysis_s) if timings.analysis_s > 0 else 0.0
    total_ips = (total / timings.total_s) if timings.total_s > 0 else 0.0

    # report.csv
    csv_path = output_dir / "report.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    summary_payload: dict[str, Any] = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "preset": config.preset,
        "mode": config.mode,
        "dry_run": config.dry_run,
        "model_version": config.model_version,
        "providers": providers or ["classical_only"],
        "total_images": total,
        "bucket_counts": dict(bucket_counts),
        "stage_counts": dict(stage_counts),
        "timings_sec": {
            "scan": round(timings.scan_s, 3),
            "decode": round(timings.decode_s, 3),
            "classify": round(timings.classify_s, 3),
            "analysis_total": round(timings.analysis_s, 3),
            "route": round(timings.route_s, 3),
            "total": round(timings.total_s, 3),
        },
        "throughput_img_per_sec": {
            "analysis": round(analysis_ips, 2),
            "end_to_end": round(total_ips, 2),
        },
    }

    # report.json
    json_path = output_dir / "report.json"
    json_payload = {
        "run": summary_payload,
        "config": config.model_dump(mode="json"),
        "images": rows,
    }
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    # run_summary.txt
    lines = [
        "=== PhotoSort Run Summary ===",
        f"Input:        {input_dir}",
        f"Output:       {output_dir}",
        f"Preset:       {config.preset} | Mode: {config.mode} | Dry-run: {config.dry_run}",
        f"Providers:    {', '.join(summary_payload['providers'])}",
        f"Model:        {config.model_version}",
        f"Total images: {total}",
        "",
        "Buckets:",
    ]
    for b in [
        "clear",
        "slightly_blurry",
        "blurry",
        "overexposed",
        "underexposed",
        "review",
        "error",
    ]:
        lines.append(f"  {b:<16} {bucket_counts.get(b, 0)}")

    lines.extend(
        [
            "",
            "Cascade decisions:",
            f"  stage_a (classical): {stage_counts.get('stage_a', 0)}",
            f"  stage_b (ONNX CNN):  {stage_counts.get('stage_b', 0)}",
            f"  errors:              {stage_counts.get('error', 0)}",
            "",
            "Timings (sec):",
            f"  Scan:     {timings.scan_s:.3f}s",
            f"  Decode:   {timings.decode_s:.3f}s",
            f"  Classify: {timings.classify_s:.3f}s",
            f"  Analysis: {timings.analysis_s:.3f}s ({analysis_ips:.1f} img/s)",
            f"  Route:    {timings.route_s:.3f}s",
            f"  Total:    {timings.total_s:.3f}s ({total_ips:.1f} img/s)",
        ]
    )
    (output_dir / "run_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_payload
