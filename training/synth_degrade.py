"""Synthetic sharp scene generator + graded blur/exposure degradation pipeline."""

from __future__ import annotations

import argparse
import csv
import math
import random
from pathlib import Path

import cv2
import numpy as np

from photosort.decision import decide_bucket
from photosort.config import ThresholdsConfig


def _disk_kernel(radius: float) -> np.ndarray:
    r = max(1, int(math.ceil(radius)))
    size = 2 * r + 1
    y, x = np.ogrid[-r : r + 1, -r : r + 1]
    mask = (x * x + y * y) <= (radius * radius)
    kernel = mask.astype(np.float32)
    s = float(np.sum(kernel))
    return kernel / (s if s > 0 else 1.0)


def _motion_kernel(length: int, angle_deg: float) -> np.ndarray:
    length = max(3, int(length))
    kernel = np.zeros((length, length), dtype=np.float32)
    center = length // 2
    rad = math.radians(angle_deg)
    dx = math.cos(rad)
    dy = math.sin(rad)
    for i in range(length):
        t = i - center
        x = int(round(center + t * dx))
        y = int(round(center + t * dy))
        if 0 <= x < length and 0 <= y < length:
            kernel[y, x] = 1.0
    s = float(np.sum(kernel))
    if s <= 0:
        kernel[center, :] = 1.0
        s = float(length)
    return kernel / s


def generate_rich_sharp_image(
    rng: np.random.Generator,
    width: int = 768,
    height: int = 576,
    with_bokeh: bool = False,
) -> np.ndarray:
    """Synthesize a rich multi-frequency photographic scene (textures, edges, color gradients)."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    # Smooth natural background sky/wall gradient
    c1 = rng.integers(35, 195, size=3).astype(np.float32)
    c2 = rng.integers(35, 195, size=3).astype(np.float32)
    t = (0.6 * (yy / height) + 0.4 * (xx / width))[..., None]
    bg = c1 * (1.0 - t) + c2 * t

    # Add soft foliage / distant shapes
    for _ in range(18):
        cx = int(rng.integers(0, width))
        cy = int(rng.integers(0, height))
        rad = int(rng.integers(20, 120))
        col = rng.integers(25, 235, size=3).tolist()
        cv2.circle(bg, (cx, cy), rad, col, thickness=-1, lineType=cv2.LINE_AA)

    # Fine background texture
    noise_bg = rng.normal(0.0, 12.0, size=(height, width, 3)).astype(np.float32)
    bg = np.clip(bg + noise_bg, 0, 255).astype(np.uint8)
    if with_bokeh:
        bg = cv2.GaussianBlur(bg, (0, 0), sigmaX=float(rng.uniform(5.0, 10.0)))

    # Crisp foreground subject (geometric architecture, fine hair/fabric lines, high-frequency detail)
    fg = bg.copy()
    mask = np.zeros((height, width), dtype=np.uint8)

    if with_bokeh:
        # Subject in center ~45% area remains razor sharp
        sub_x0, sub_x1 = width // 4, (3 * width) // 4
        sub_y0, sub_y1 = height // 5, (4 * height) // 5
        cv2.rectangle(mask, (sub_x0, sub_y0), (sub_x1, sub_y1), 255, thickness=-1)
    else:
        mask[:, :] = 255

    # Draw crisp multi-scale structures inside foreground canvas
    canvas = bg.copy()
    n_shapes = int(rng.integers(45, 90))
    for _ in range(n_shapes):
        col = rng.integers(10, 248, size=3).tolist()
        kind = int(rng.integers(0, 4))
        if kind == 0:
            p1 = (int(rng.integers(0, width)), int(rng.integers(0, height)))
            p2 = (int(rng.integers(0, width)), int(rng.integers(0, height)))
            cv2.line(canvas, p1, p2, col, thickness=int(rng.integers(1, 4)), lineType=cv2.LINE_AA)
        elif kind == 1:
            p1 = (int(rng.integers(0, width - 30)), int(rng.integers(0, height - 30)))
            p2 = (p1[0] + int(rng.integers(12, 110)), p1[1] + int(rng.integers(12, 110)))
            th = -1 if rng.random() < 0.4 else int(rng.integers(1, 3))
            cv2.rectangle(canvas, p1, p2, col, thickness=th, lineType=cv2.LINE_AA)
        elif kind == 2:
            c = (int(rng.integers(0, width)), int(rng.integers(0, height)))
            r = int(rng.integers(4, 55))
            th = -1 if rng.random() < 0.35 else int(rng.integers(1, 3))
            cv2.circle(canvas, c, r, col, thickness=th, lineType=cv2.LINE_AA)
        else:
            # Fine checkerboard / text-like crisp ticks
            x0 = int(rng.integers(20, width - 80))
            y0 = int(rng.integers(20, height - 40))
            cv2.putText(
                canvas,
                f"IMG-{int(rng.integers(100, 999))}",
                (x0, y0),
                cv2.FONT_HERSHEY_SIMPLEX,
                float(rng.uniform(0.5, 1.3)),
                col,
                thickness=int(rng.integers(1, 3)),
                lineType=cv2.LINE_AA,
            )

    # Subtle micro-texture (e.g. fabric/skin grain)
    micro = rng.normal(0.0, 6.0, size=(height, width, 3)).astype(np.float32)
    canvas = np.clip(canvas.astype(np.float32) + micro, 0, 255).astype(np.uint8)

    if with_bokeh:
        mask_f = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (21, 21), sigmaX=5.0)[..., None]
        fg = np.clip(canvas.astype(np.float32) * mask_f + bg.astype(np.float32) * (1.0 - mask_f), 0, 255).astype(np.uint8)
        return fg
    return canvas


def apply_sharpness_degradation(
    rgb: np.ndarray,
    sharp_label: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply graded blur corresponding to 0=sharp, 1=soft, 2=blurry."""
    if sharp_label == 0:
        return rgb.copy()

    mode = int(rng.integers(0, 3))  # 0=gaussian, 1=defocus disk, 2=motion
    if sharp_label == 1:
        if mode == 0:
            sigma = float(rng.uniform(0.95, 1.55))
            return cv2.GaussianBlur(rgb, (0, 0), sigmaX=sigma)
        if mode == 1:
            kernel = _disk_kernel(float(rng.uniform(1.6, 2.5)))
            return cv2.filter2D(rgb, -1, kernel)
        kernel = _motion_kernel(int(rng.integers(5, 9)), float(rng.uniform(0, 180)))
        return cv2.filter2D(rgb, -1, kernel)

    # sharp_label == 2 (heavy blur)
    if mode == 0:
        sigma = float(rng.uniform(2.6, 5.2))
        return cv2.GaussianBlur(rgb, (0, 0), sigmaX=sigma)
    if mode == 1:
        kernel = _disk_kernel(float(rng.uniform(3.8, 7.5)))
        return cv2.filter2D(rgb, -1, kernel)
    kernel = _motion_kernel(int(rng.integers(12, 24)), float(rng.uniform(0, 180)))
    return cv2.filter2D(rgb, -1, kernel)


def apply_exposure_degradation(
    rgb: np.ndarray,
    exp_label: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply graded exposure shift corresponding to 0=ok, 1=under, 2=over."""
    f = rgb.astype(np.float32) / 255.0
    if exp_label == 0:
        gamma = float(rng.uniform(0.90, 1.12))
        gain = float(rng.uniform(0.88, 1.12))
        out = np.power(np.clip(f, 0.0, 1.0), gamma) * gain
    elif exp_label == 1:
        # Underexposed: low gain + high gamma crushing shadows
        gain = float(rng.uniform(0.14, 0.34))
        gamma = float(rng.uniform(1.6, 2.4))
        out = np.power(np.clip(f, 0.0, 1.0), gamma) * gain
    else:
        # Overexposed: high gain + low gamma + lift clipping highlights
        gain = float(rng.uniform(1.85, 2.85))
        gamma = float(rng.uniform(0.45, 0.72))
        lift = float(rng.uniform(0.12, 0.28))
        out = np.power(np.clip(f, 0.0, 1.0), gamma) * gain + lift

    # Mild sensor noise
    noise_std = float(rng.uniform(0.005, 0.025))
    out = out + rng.normal(0.0, noise_std, size=out.shape).astype(np.float32)
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def _label_to_bucket(sharp_label: int, exp_label: int) -> str:
    if exp_label == 1:
        return "underexposed"
    if exp_label == 2:
        return "overexposed"
    if sharp_label == 2:
        return "blurry"
    if sharp_label == 1:
        return "slightly_blurry"
    return "clear"


def build_synthetic_dataset(
    out_dir: Path,
    num_sources: int = 240,
    variants_per_source: int = 6,
    source_dir: Path | None = None,
    seed: int = 42,
) -> Path:
    """Create train/val/test/gold splits on disk without source-image leakage."""
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)

    real_sources: list[Path] = []
    if source_dir is not None and source_dir.is_dir():
        real_sources = sorted(
            p
            for p in source_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )

    total_sources = len(real_sources) if real_sources else num_sources
    source_indices = list(range(total_sources))
    py_rng.shuffle(source_indices)

    # 70% train, 15% val, 15% test
    n_train = int(0.70 * total_sources)
    n_val = int(0.15 * total_sources)
    split_map: dict[int, str] = {}
    for pos, src_idx in enumerate(source_indices):
        if pos < n_train:
            split_map[src_idx] = "train"
        elif pos < n_train + n_val:
            split_map[src_idx] = "val"
        else:
            split_map[src_idx] = "test"

    # Balanced combinations of (sharp_label, exp_label)
    combos = [
        (0, 0),  # clear
        (0, 0),  # extra clear weight
        (1, 0),  # slightly blurry
        (2, 0),  # heavy blurry
        (0, 1),  # underexposed
        (0, 2),  # overexposed
        (1, 1),  # soft + under
        (2, 2),  # blurry + over
    ]

    rows: list[dict[str, str | int]] = []
    sample_id = 0

    for src_idx in range(total_sources):
        split = split_map[src_idx]
        if real_sources:
            bgr = cv2.imdecode(np.fromfile(str(real_sources[src_idx]), dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            base_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = base_rgb.shape[:2]
            if max(h, w) > 1024:
                scale = 1024.0 / max(h, w)
                base_rgb = cv2.resize(base_rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        else:
            use_bokeh = (src_idx % 4 == 0)
            base_rgb = generate_rich_sharp_image(rng, with_bokeh=use_bokeh)

        chosen_combos = py_rng.sample(combos, k=min(variants_per_source, len(combos)))
        for sharp_lbl, exp_lbl in chosen_combos:
            degraded = apply_sharpness_degradation(base_rgb, sharp_lbl, rng)
            degraded = apply_exposure_degradation(degraded, exp_lbl, rng)

            fname = f"sample_{sample_id:06d}_s{sharp_lbl}_e{exp_lbl}.jpg"
            fpath = img_dir / fname
            jpeg_q = int(rng.integers(78, 96))
            bgr_out = cv2.cvtColor(degraded, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(fpath), bgr_out, [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])

            rows.append(
                {
                    "sample_id": sample_id,
                    "source_id": src_idx,
                    "split": split,
                    "path": f"images/{fname}",
                    "sharpness_label": sharp_lbl,
                    "exposure_label": exp_lbl,
                    "bucket": _label_to_bucket(sharp_lbl, exp_lbl),
                }
            )
            sample_id += 1

    manifest_path = out_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["sample_id", "source_id", "split", "path", "sharpness_label", "exposure_label", "bucket"],
        )
        writer.writeheader()
        writer.writerows(rows)

    # Also write a gold test CSV compatible with `photosort eval --gold`
    gold_path = out_dir / "gold_test.csv"
    with gold_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "bucket", "sharpness_label", "exposure_label"])
        writer.writeheader()
        for r in rows:
            if r["split"] == "test":
                writer.writerow(
                    {
                        "path": r["path"],
                        "bucket": r["bucket"],
                        "sharpness_label": r["sharpness_label"],
                        "exposure_label": r["exposure_label"],
                    }
                )

    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic graded photo quality dataset.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/synth"))
    parser.add_argument("--source-dir", type=Path, default=None, help="Optional folder of real sharp photos.")
    parser.add_argument("--num-sources", type=int, default=240)
    parser.add_argument("--variants", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = build_synthetic_dataset(
        out_dir=args.out_dir,
        num_sources=args.num_sources,
        variants_per_source=args.variants,
        source_dir=args.source_dir,
        seed=args.seed,
    )
    print(f"Dataset generated at {manifest}")


if __name__ == "__main__":
    main()
