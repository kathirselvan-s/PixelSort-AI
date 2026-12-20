"""Typer CLI entry point for PhotoSort (Phase 1)."""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Optional

import numpy as np
import typer
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from photosort.cascade import classify_batch
from photosort.config import load_config
from photosort.decode import DecodedImage, decode_one
from photosort.features import extract_classical_features
from photosort.model.infer_onnx import OnnxPhotoSortPredictor
from photosort.pipeline import run_pipeline
from photosort.router import undo_from_manifest
from photosort.scanner import ScannedFile, scan_directory
from photosort.tiling import aggregate_tile_sharpness, score_tiles

app = typer.Typer(
    name="photosort",
    help="Automated Photo Sorting & Classification System (Phase 1 CLI).",
    no_args_is_help=True,
)
console = Console()


def _fail(msg: str, verbose: bool = False, exc: Exception | None = None) -> None:
    console.print(f"[bold red]Error:[/bold red] {msg}")
    if verbose and exc is not None:
        console.print_exception()
    raise typer.Exit(code=1)


@app.command("run")
def cmd_run(
    input_dir: Path = typer.Option(..., "--input", "-i", help="Input folder containing photos."),
    output_dir: Path = typer.Option(..., "--output", "-o", help="Destination folder for sorted output."),
    mode: Optional[str] = typer.Option(None, "--mode", "-m", help="Routing mode: link | copy | move."),
    preset: Optional[str] = typer.Option(None, "--preset", "-p", help="Strictness preset: strict | balanced | lenient."),
    config_file: Optional[Path] = typer.Option(None, "--config", "-c", help="Optional custom YAML config."),
    device: Optional[str] = typer.Option(None, "--device", "-d", help="Inference device: auto | cuda | cpu."),
    workers: Optional[int] = typer.Option(None, "--workers", "-w", help="Decode worker count."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Simulate sorting without writing sorted files."),
    recursive: bool = typer.Option(False, "--recursive", "-r", help="Scan subdirectories recursively."),
    resume: bool = typer.Option(False, "--resume", help="Skip image hashes already present in report.json."),
    classical_only: bool = typer.Option(False, "--classical-only", help="Disable Stage B CNN (Stage A baseline)."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show full tracebacks on error."),
) -> None:
    """Scan, classify, and safely sort photos into Clear / Slightly Blurry / Defects / Needs Review."""
    try:
        if not input_dir.is_dir():
            _fail(f"Input directory does not exist: {input_dir}")

        overrides: dict = {
            "mode": mode,
            "preset": preset,
            "device": device,
            "workers": workers,
            "dry_run": dry_run if dry_run else None,
            "recursive": recursive if recursive else None,
            "resume": resume if resume else None,
        }
        cfg = load_config(preset=preset, config_path=config_file, overrides=overrides)

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task_id = progress.add_task("Initializing...", total=1)

            def _on_progress(done: int, total: int, desc: str) -> None:
                progress.update(task_id, total=max(1, total), completed=done, description=desc)

            result = run_pipeline(
                input_dir=input_dir,
                output_dir=output_dir,
                config=cfg,
                classical_only=classical_only,
                progress_cb=_on_progress,
            )

        summary = result.summary
        table = Table(title="PhotoSort Run Summary", show_header=True, header_style="bold cyan")
        table.add_column("Bucket", style="bold")
        table.add_column("Count", justify="right")
        for b in [
            "clear",
            "slightly_blurry",
            "blurry",
            "overexposed",
            "underexposed",
            "review",
            "error",
        ]:
            table.add_row(b, str(summary["bucket_counts"].get(b, 0)))

        console.print(table)
        t = summary["timings_sec"]
        tp = summary["throughput_img_per_sec"]
        console.print(
            f"[green]Done[/green] | Images: {summary['total_images']} | "
            f"Providers: {', '.join(summary['providers'])} | "
            f"Analysis: {t['analysis_total']:.2f}s ({tp['analysis']:.1f} img/s) | "
            f"Total: {t['total']:.2f}s"
        )
        console.print(f"Reports written to [bold]{output_dir}[/bold]")
    except typer.Exit:
        raise
    except Exception as exc:
        _fail(str(exc), verbose=verbose, exc=exc)


@app.command("explain")
def cmd_explain(
    image_path: Path = typer.Argument(..., help="Path to a single image to inspect."),
    preset: str = typer.Option("balanced", "--preset", "-p", help="Threshold preset."),
    device: str = typer.Option("auto", "--device", "-d", help="Inference device: auto | cuda | cpu."),
    classical_only: bool = typer.Option(False, "--classical-only", help="Use classical metrics only."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Inspect per-tile sharpness scores, classical metrics, and final decision for one image."""
    try:
        if not image_path.is_file():
            _fail(f"Image file not found: {image_path}")
        cfg = load_config(preset=preset, overrides={"device": device, "enable_cascade": False})
        scanned = ScannedFile(
            image_id="explain",
            path=image_path,
            relative_path=Path(image_path.name),
            size_bytes=image_path.stat().st_size,
        )
        decoded = decode_one(scanned, target_long_side=cfg.image_size)
        if decoded.error or decoded.rgb is None:
            _fail(decoded.error or "Failed to decode image")

        predictor = None
        if not classical_only and cfg.resolved_model_path().is_file():
            cal_path = cfg.resolved_calibration_path()
            predictor = OnnxPhotoSortPredictor(
                model_path=cfg.resolved_model_path(),
                device=cfg.device,
                calibration_path=cal_path if cal_path.is_file() else None,
            )

        res = classify_batch([decoded], config=cfg, predictor=predictor)[0]
        feats = extract_classical_features(decoded.rgb)
        tiles = score_tiles(decoded.rgb, grid=cfg.tiles, center_weight_strength=cfg.center_weight)
        top_lap, top_ten = aggregate_tile_sharpness(tiles, top_tile_ratio=cfg.top_tile_ratio)

        console.print(f"[bold]Image:[/bold] {image_path} ({decoded.orig_width}x{decoded.orig_height})")
        if res.decision:
            console.print(
                f"[bold]Decision:[/bold] {res.decision.bucket} | "
                f"sharpness={res.decision.sharpness_class} ({res.decision.sharpness_score:.3f}) | "
                f"exposure={res.decision.exposure_class} | "
                f"confidence={res.decision.confidence:.3f} | "
                f"decided_by={res.decided_by}"
            )
            console.print(f"[bold]Reason:[/bold] {res.decision.reason}")

        # Tile grid heatmap table
        rows, cols = cfg.tiles
        grid_table = Table(title="Per-Tile Sharpness Heatmap (Laplacian / Tenengrad)")
        for c in range(cols):
            grid_table.add_column(f"Col {c}", justify="center")
        tile_map = {(t.row, t.col): t for t in tiles}
        for r in range(rows):
            row_cells = []
            for c in range(cols):
                t = tile_map.get((r, c))
                if t is None:
                    row_cells.append("-")
                else:
                    color = "green" if t.laplacian_var >= cfg.thresholds.stage_a_sharp_laplacian_min else (
                        "yellow" if t.laplacian_var > cfg.thresholds.stage_a_blurry_laplacian_max else "red"
                    )
                    row_cells.append(f"[{color}]{t.laplacian_var:.0f} / {t.tenengrad:.0f}[/{color}]")
            grid_table.add_row(*row_cells)
        console.print(grid_table)
        console.print(
            f"Top-tile Lap={top_lap:.1f}, Ten={top_ten:.1f} | "
            f"Luma={feats.mean_luma:.1f}, ClipLow={feats.clip_low_pct:.3f}, "
            f"ClipHigh={feats.clip_high_pct:.3f}, FFT_HF={feats.hf_ratio:.3f}"
        )
    except typer.Exit:
        raise
    except Exception as exc:
        _fail(str(exc), verbose=verbose, exc=exc)


@app.command("undo")
def cmd_undo(
    manifest: Path = typer.Option(..., "--manifest", "-m", help="Path to report.json manifest."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview undo actions without modifying files."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Reverse a previous run's move/link/copy actions using report.json."""
    try:
        stats = undo_from_manifest(manifest, dry_run=dry_run)
        console.print(
            f"[green]Undo complete[/green] (dry_run={dry_run}): "
            f"restored={stats['restored']}, removed={stats['removed']}, skipped={stats['skipped']}"
        )
    except Exception as exc:
        _fail(str(exc), verbose=verbose, exc=exc)


@app.command("eval")
def cmd_eval(
    gold_csv: Path = typer.Option(..., "--gold", "-g", help="CSV with columns: path,bucket (or sharpness_class,exposure_class)."),
    preset: str = typer.Option("balanced", "--preset", "-p", help="Threshold preset."),
    device: str = typer.Option("auto", "--device", "-d", help="Inference device: auto | cuda | cpu."),
    classical_only: bool = typer.Option(False, "--classical-only", help="Evaluate classical baseline only."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Evaluate PhotoSort predictions against a ground-truth labelled CSV."""
    try:
        if not gold_csv.is_file():
            _fail(f"Gold CSV not found: {gold_csv}")
        cfg = load_config(preset=preset, overrides={"device": device})
        predictor = None
        if not classical_only and cfg.resolved_model_path().is_file():
            cal_path = cfg.resolved_calibration_path()
            predictor = OnnxPhotoSortPredictor(
                model_path=cfg.resolved_model_path(),
                device=cfg.device,
                calibration_path=cal_path if cal_path.is_file() else None,
                batch_size=cfg.batch_size,
            )

        with gold_csv.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            _fail("Gold CSV is empty.")

        y_true: list[str] = []
        y_pred: list[str] = []
        decided_by_counts: dict[str, int] = {"stage_a": 0, "stage_b": 0, "error": 0}

        batch_decoded = []
        base_dir = gold_csv.parent
        for row in rows:
            raw_path = Path(row["path"])
            img_path = raw_path if raw_path.is_absolute() else (base_dir / raw_path)
            sf = ScannedFile(
                image_id=str(img_path),
                path=img_path,
                relative_path=Path(img_path.name),
                size_bytes=img_path.stat().st_size if img_path.is_file() else 0,
            )
            batch_decoded.append(decode_one(sf, target_long_side=cfg.image_size))
            y_true.append(row["bucket"].strip())

        t0 = time.perf_counter()
        preds = classify_batch(batch_decoded, config=cfg, predictor=predictor)
        elapsed = time.perf_counter() - t0

        for p in preds:
            decided_by_counts[p.decided_by] = decided_by_counts.get(p.decided_by, 0) + 1
            y_pred.append(p.decision.bucket if p.decision else "error")

        # Filter out review/error for core accuracy metrics while tracking review rate separately
        review_count = sum(1 for p in y_pred if p == "review")
        review_rate = review_count / max(1, len(y_pred))

        # Keeper-loss: gold == clear routed to defects (blurry / overexposed / underexposed)
        defects = {"blurry", "overexposed", "underexposed"}
        clear_total = sum(1 for t in y_true if t == "clear")
        keeper_loss = sum(1 for t, p in zip(y_true, y_pred) if t == "clear" and p in defects)
        keeper_loss_rate = keeper_loss / max(1, clear_total)

        # Heavy-blur leakage into clear
        blur_total = sum(1 for t in y_true if t == "blurry")
        blur_leak = sum(1 for t, p in zip(y_true, y_pred) if t == "blurry" and p == "clear")
        blur_leak_rate = blur_leak / max(1, blur_total)

        labels = sorted(set(y_true))
        macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))

        console.print(classification_report(y_true, y_pred, labels=labels, zero_division=0))
        console.print(f"[bold]Macro-F1:[/bold] {macro_f1:.4f}")
        console.print(f"[bold]Keeper-loss rate (clear -> defects):[/bold] {keeper_loss_rate:.2%} ({keeper_loss}/{clear_total})")
        console.print(f"[bold]Heavy-blur leakage (blurry -> clear):[/bold] {blur_leak_rate:.2%} ({blur_leak}/{blur_total})")
        console.print(f"[bold]Needs-Review rate:[/bold] {review_rate:.2%} ({review_count}/{len(y_pred)})")
        console.print(f"[bold]Cascade split:[/bold] {decided_by_counts} | Time: {elapsed:.2f}s")
        cm_labels = sorted(set(y_true) | set(y_pred))
        cm = confusion_matrix(y_true, y_pred, labels=cm_labels)
        console.print(f"Confusion Matrix labels={cm_labels}:\n{cm}")
    except typer.Exit:
        raise
    except Exception as exc:
        _fail(str(exc), verbose=verbose, exc=exc)


@app.command("benchmark")
def cmd_benchmark(
    input_dir: Path = typer.Option(..., "--input", "-i", help="Folder of images to benchmark."),
    device: str = typer.Option("auto", "--device", "-d", help="auto | cuda | cpu"),
    workers: int = typer.Option(8, "--workers", "-w", help="Decode workers."),
    classical_only: bool = typer.Option(False, "--classical-only", help="Benchmark Stage A only."),
    target_count: int = typer.Option(5000, "--target-count", help="Target image count to project timing to."),
) -> None:
    """Measure per-stage analysis throughput and project 5,000-image runtime."""
    if not input_dir.is_dir():
        _fail(f"Input directory not found: {input_dir}")

    cfg = load_config(overrides={"device": device, "workers": workers, "dry_run": True})
    t0 = time.perf_counter()
    scanned = scan_directory(input_dir, recursive=True, workers=cfg.resolved_workers())
    scan_s = time.perf_counter() - t0
    if not scanned:
        _fail("No images found in benchmark directory.")

    predictor = None
    providers = ["classical_only"]
    if not classical_only and cfg.resolved_model_path().is_file():
        cal_path = cfg.resolved_calibration_path()
        predictor = OnnxPhotoSortPredictor(
            model_path=cfg.resolved_model_path(),
            device=cfg.device,
            calibration_path=cal_path if cal_path.is_file() else None,
            batch_size=cfg.batch_size,
        )
        providers = list(predictor.active_providers)
        # Warmup GPU session
        dummy_p = np.zeros((4, 4, cfg.patch_size, cfg.patch_size), dtype=np.float32)
        dummy_f = np.zeros((4, 10), dtype=np.float32)
        predictor.predict_probs(dummy_p, dummy_f)

    from photosort.decode import decode_batch

    if predictor is not None and predictor.using_gpu:
        import torch

        if torch.cuda.is_available():
            from photosort.gpu_stage_a import compute_stage_a_gpu_batch

            dummy_dec = [
                DecodedImage(
                    scanned=scanned[0],
                    rgb=np.zeros((256, 256, 3), dtype=np.uint8),
                )
            ]
            compute_stage_a_gpu_batch(dummy_dec, grid=cfg.tiles, center_weight_strength=cfg.center_weight)

    decode_s = 0.0
    cls_s = 0.0
    stage_a_n = 0
    stage_b_n = 0
    chunk_size = 256
    workers_n = cfg.resolved_workers()

    for start in range(0, len(scanned), chunk_size):
        chunk = scanned[start : start + chunk_size]
        t1 = time.perf_counter()
        decoded = decode_batch(chunk, target_long_side=cfg.image_size, workers=workers_n)
        decode_s += time.perf_counter() - t1

        t2 = time.perf_counter()
        classified = classify_batch(decoded, config=cfg, predictor=predictor)
        cls_s += time.perf_counter() - t2

        stage_a_n += sum(1 for c in classified if c.decided_by == "stage_a")
        stage_b_n += sum(1 for c in classified if c.decided_by == "stage_b")

    n = len(scanned)
    analysis_s = scan_s + decode_s + cls_s
    ips = n / max(1e-6, analysis_s)
    projected_s = target_count / max(1e-6, ips)

    console.print(f"[bold]Benchmark ({n} images)[/bold] | Providers: {providers}")
    console.print(f"  Scan:     {scan_s:.3f}s")
    console.print(f"  Decode:   {decode_s:.3f}s")
    console.print(f"  Classify: {cls_s:.3f}s (Stage A: {stage_a_n}, Stage B: {stage_b_n})")
    console.print(f"  Analysis: {analysis_s:.3f}s ({ips:.1f} img/s)")
    console.print(f"  Projected {target_count} images: [bold cyan]{projected_s:.2f}s[/bold cyan]")


if __name__ == "__main__":
    app()
