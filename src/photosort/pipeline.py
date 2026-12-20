"""End-to-end photo sorting pipeline orchestrator."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from photosort.cascade import ImageClassification, classify_batch
from photosort.config import PhotoSortConfig
from photosort.decode import decode_batch
from photosort.model.infer_onnx import OnnxPhotoSortPredictor
from photosort.report import RunTimings, write_reports
from photosort.router import RoutedRecord, load_processed_image_ids, route_classifications
from photosort.scanner import ScannedFile, scan_directory


@dataclass(slots=True)
class PipelineRunOutput:
    """Returned artifacts and metrics from a full PhotoSort run."""

    records: list[RoutedRecord]
    summary: dict
    timings: RunTimings


def run_pipeline(
    input_dir: Path,
    output_dir: Path,
    config: PhotoSortConfig,
    classical_only: bool = False,
    chunk_size: int = 256,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> PipelineRunOutput:
    """Execute scan -> decode -> Stage A/B classify -> route -> report."""
    t_start = time.perf_counter()
    timings = RunTimings()

    if progress_cb:
        progress_cb(0, 1, "Scanning input directory...")

    t0 = time.perf_counter()
    workers = config.resolved_workers()
    scanned_all: list[ScannedFile] = scan_directory(
        input_dir,
        recursive=config.recursive,
        workers=workers,
    )
    if config.resume:
        done_ids = load_processed_image_ids(output_dir)
        scanned = [sf for sf in scanned_all if sf.image_id not in done_ids]
    else:
        scanned = scanned_all
    timings.scan_s = time.perf_counter() - t0

    predictor: OnnxPhotoSortPredictor | None = None
    providers: list[str] = ["classical_only"]
    if not classical_only:
        model_path = config.resolved_model_path()
        if model_path.is_file():
            cal_path = config.resolved_calibration_path()
            predictor = OnnxPhotoSortPredictor(
                model_path=model_path,
                device=config.device,
                calibration_path=cal_path if cal_path.is_file() else None,
                batch_size=config.batch_size,
            )
            providers = list(predictor.active_providers)
        else:
            providers = ["classical_only (model missing)"]

    total = len(scanned)
    all_classifications: list[ImageClassification] = []

    if progress_cb:
        progress_cb(0, max(1, total), f"Processing {total} images...")

    processed = 0
    for start in range(0, total, chunk_size):
        chunk = scanned[start : start + chunk_size]

        t_dec0 = time.perf_counter()
        decoded = decode_batch(
            chunk,
            target_long_side=config.image_size,
            workers=workers,
        )
        timings.decode_s += time.perf_counter() - t_dec0

        t_cls0 = time.perf_counter()
        classified = classify_batch(decoded, config=config, predictor=predictor)
        timings.classify_s += time.perf_counter() - t_cls0

        all_classifications.extend(classified)
        processed += len(chunk)
        if progress_cb:
            progress_cb(processed, max(1, total), f"Analyzed {processed}/{total}")

    t_rt0 = time.perf_counter()
    records = route_classifications(
        all_classifications,
        output_dir=output_dir,
        mode=config.mode,
        dry_run=config.dry_run,
    )
    timings.route_s = time.perf_counter() - t_rt0
    timings.total_s = time.perf_counter() - t_start

    summary = write_reports(
        records=records,
        input_dir=input_dir,
        output_dir=output_dir,
        config=config,
        timings=timings,
        providers=providers,
    )
    return PipelineRunOutput(records=records, summary=summary, timings=timings)
