"""Safe non-destructive file routing (link, copy, move), dry-run, resume, and undo."""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from photosort.cascade import ImageClassification
from photosort.decision import bucket_relative_dir

RoutingMode = Literal["copy", "link", "move"]


@dataclass(slots=True)
class RoutedRecord:
    """Classification result augmented with destination routing path."""

    classification: ImageClassification
    dest_path: str
    action_taken: str


def _resolve_unique_dest(dest_dir: Path, src_path: Path, image_id: str) -> Path:
    """Avoid overwriting existing files if two source folders have same filename."""
    candidate = dest_dir / src_path.name
    if not candidate.exists():
        return candidate
    stem = src_path.stem
    suffix = src_path.suffix
    return dest_dir / f"{stem}_{image_id[:8]}{suffix}"


def route_classifications(
    classifications: list[ImageClassification],
    output_dir: Path,
    mode: RoutingMode = "link",
    dry_run: bool = False,
) -> list[RoutedRecord]:
    """Route classified images into sorted bucket folders without losing originals."""
    records: list[RoutedRecord] = []

    if not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)

    for item in classifications:
        if item.decision is None or item.decided_by == "error":
            records.append(
                RoutedRecord(
                    classification=item,
                    dest_path="",
                    action_taken="skipped_error",
                )
            )
            continue

        src = Path(item.path)
        bucket_dir = output_dir / bucket_relative_dir(item.decision.bucket)
        dest = _resolve_unique_dest(bucket_dir, src, item.image_id)

        if dry_run:
            records.append(
                RoutedRecord(
                    classification=item,
                    dest_path=str(dest),
                    action_taken=f"dry_run_{mode}",
                )
            )
            continue

        bucket_dir.mkdir(parents=True, exist_ok=True)
        action = mode

        if mode == "link":
            try:
                os.link(src, dest)
                action = "hardlink"
            except OSError:
                try:
                    os.symlink(src.resolve(), dest)
                    action = "symlink"
                except OSError:
                    shutil.copy2(src, dest)
                    action = "copy_fallback"
        elif mode == "copy":
            shutil.copy2(src, dest)
            action = "copy"
        elif mode == "move":
            shutil.move(str(src), str(dest))
            action = "move"
        else:
            raise ValueError(f"Unsupported routing mode: {mode}")

        records.append(
            RoutedRecord(
                classification=item,
                dest_path=str(dest),
                action_taken=action,
            )
        )

    return records


def load_processed_image_ids(output_dir: Path) -> set[str]:
    """Load already-processed image_ids from existing report.json for --resume."""
    manifest = output_dir / "report.json"
    if not manifest.is_file():
        return set()
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        rows = data.get("images", [])
        return {
            str(r["image_id"])
            for r in rows
            if r.get("image_id") and r.get("bucket") != "error"
        }
    except Exception:
        return set()


def undo_from_manifest(manifest_path: Path, dry_run: bool = False) -> dict[str, int]:
    """Reverse routing recorded in report.json (moves back or removes created links/copies)."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    run_info = data.get("run", {})
    mode = run_info.get("mode", "link")
    rows = data.get("images", [])

    restored = 0
    removed = 0
    skipped = 0

    for row in rows:
        src = Path(row.get("path", ""))
        dest = Path(row.get("dest_path", ""))
        action = row.get("action_taken", "")
        if not dest or str(dest) == "" or not dest.exists():
            skipped += 1
            continue

        if dry_run:
            if mode == "move" or action == "move":
                restored += 1
            else:
                removed += 1
            continue

        if mode == "move" or action == "move":
            src.parent.mkdir(parents=True, exist_ok=True)
            if not src.exists():
                shutil.move(str(dest), str(src))
                restored += 1
            else:
                skipped += 1
        elif action in {"hardlink", "symlink", "copy", "copy_fallback", "link"}:
            dest.unlink(missing_ok=True)
            removed += 1
        else:
            skipped += 1

    return {"restored": restored, "removed": removed, "skipped": skipped}
