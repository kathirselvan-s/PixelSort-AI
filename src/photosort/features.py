"""Classical sharpness/exposure features and edge-channel extraction (fast single-pass)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Prevent OpenCV internal threadpool oversubscription inside ThreadPoolExecutor workers
cv2.setNumThreads(1)

FEATURE_NAMES: tuple[str, ...] = (
    "laplacian_var",
    "tenengrad",
    "edge_density",
    "edge_width",
    "hf_ratio",
    "local_contrast",
    "clip_low_pct",
    "clip_high_pct",
    "mean_luma",
    "dynamic_range",
)


@dataclass(slots=True)
class ClassicalFeatures:
    """Classical sharpness and exposure scalars for Stage A and CNN late fusion."""

    laplacian_var: float
    tenengrad: float
    edge_density: float
    edge_width: float
    hf_ratio: float
    local_contrast: float
    clip_low_pct: float
    clip_high_pct: float
    mean_luma: float
    dynamic_range: float

    def to_vector(self) -> np.ndarray:
        """Return log/range-scaled 10-D float32 vector for CNN late fusion."""
        return np.array(
            [
                np.log1p(max(0.0, self.laplacian_var)) / 8.0,
                np.log1p(max(0.0, self.tenengrad)) / 10.0,
                float(np.clip(self.edge_density * 4.0, 0.0, 2.0)),
                float(np.clip(self.edge_width / 10.0, 0.0, 2.0)),
                float(np.clip(self.hf_ratio * 2.0, 0.0, 2.0)),
                float(np.clip(self.local_contrast / 64.0, 0.0, 2.0)),
                float(np.clip(self.clip_low_pct, 0.0, 1.0)),
                float(np.clip(self.clip_high_pct, 0.0, 1.0)),
                float(np.clip(self.mean_luma / 255.0, 0.0, 1.0)),
                float(np.clip(self.dynamic_range / 255.0, 0.0, 1.0)),
            ],
            dtype=np.float32,
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "laplacian_var": float(self.laplacian_var),
            "tenengrad": float(self.tenengrad),
            "edge_density": float(self.edge_density),
            "edge_width": float(self.edge_width),
            "hf_ratio": float(self.hf_ratio),
            "local_contrast": float(self.local_contrast),
            "clip_low_pct": float(self.clip_low_pct),
            "clip_high_pct": float(self.clip_high_pct),
            "mean_luma": float(self.mean_luma),
            "dynamic_range": float(self.dynamic_range),
        }


def compute_edge_channel(rgb_or_gray: np.ndarray) -> np.ndarray:
    """Compute normalized [0, 1] float32 edge response map (Sobel + Laplacian fusion)."""
    if rgb_or_gray.ndim == 3:
        gray = cv2.cvtColor(rgb_or_gray, cv2.COLOR_RGB2GRAY)
    else:
        gray = rgb_or_gray
    gray_f = gray.astype(np.float32) * (1.0 / 255.0)

    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    sobel_mag = cv2.magnitude(gx, gy)
    lap = np.abs(cv2.Laplacian(gray_f, cv2.CV_32F, ksize=3))

    edge = 0.65 * sobel_mag + 0.35 * lap
    return np.clip(edge * (1.0 / 0.85), 0.0, 1.0).astype(np.float32)


def _fft_hf_ratio(gray: np.ndarray) -> float:
    """Fast high-frequency energy ratio via 2D DFT on a 128x128 grayscale downscale."""
    small = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
    small -= float(np.mean(small))
    dft = cv2.dft(small, flags=cv2.DFT_COMPLEX_OUTPUT)
    mag2 = dft[:, :, 0] ** 2 + dft[:, :, 1] ** 2
    # Shift low-freq corners to center
    mag2_shift = np.fft.fftshift(mag2)
    total = float(np.sum(mag2_shift)) + 1e-8
    # Central 32x32 square (~radius 16) contains low-frequency energy
    lf_energy = float(np.sum(mag2_shift[48:80, 48:80]))
    return float(np.clip((total - lf_energy) / total, 0.0, 1.0))


def _fast_exposure_stats(gray: np.ndarray, need_dynamic_range: bool = True) -> tuple[float, float, float, float]:
    """Compute (mean_luma, clip_low_pct, clip_high_pct, dynamic_range) in OpenCV C++."""
    total = float(gray.size)
    if total <= 0:
        return 0.0, 0.0, 0.0, 0.0

    mean_luma = float(cv2.mean(gray)[0])
    low_mask = cv2.threshold(gray, 8, 255, cv2.THRESH_BINARY_INV)[1]
    high_mask = cv2.threshold(gray, 246, 255, cv2.THRESH_BINARY)[1]
    clip_low_pct = float(cv2.countNonZero(low_mask) / total)
    clip_high_pct = float(cv2.countNonZero(high_mask) / total)

    if not need_dynamic_range:
        return mean_luma, clip_low_pct, clip_high_pct, 180.0

    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    cdf = np.cumsum(hist) / total
    p1 = float(np.searchsorted(cdf, 0.01))
    p99 = float(np.searchsorted(cdf, 0.99))
    dynamic_range = max(0.0, p99 - p1)
    return mean_luma, clip_low_pct, clip_high_pct, dynamic_range


def compute_sharpness_maps(
    gray: np.ndarray,
    compute_mag: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Compute (laplacian, grad_sq, grad_mag) once for reuse across full image and tiles."""
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_sq = cv2.add(cv2.multiply(gx, gx), cv2.multiply(gy, gy))
    grad_mag = cv2.sqrt(grad_sq) if compute_mag else None
    return lap, grad_sq, grad_mag


def scalars_from_maps(
    gray: np.ndarray,
    lap: np.ndarray,
    grad_sq: np.ndarray,
    grad_mag: np.ndarray,
    full_detail: bool = True,
) -> tuple[float, float, float, float, float]:
    """Derive (laplacian_var, tenengrad, edge_density, edge_width, local_contrast) from precomputed maps."""
    _, std_lap = cv2.meanStdDev(lap)
    lap_var = float(std_lap[0, 0] ** 2)
    tenengrad = float(np.mean(grad_sq))

    if not full_detail:
        _, std_gray = cv2.meanStdDev(gray[::4, ::4])
        return lap_var, tenengrad, 0.0, 4.0, float(std_gray[0, 0])

    strong_edges = grad_mag > 45.0
    edge_density = float(np.mean(strong_edges))

    if np.any(strong_edges):
        mean_grad = float(np.mean(grad_mag[strong_edges]))
        mean_lap = float(np.mean(np.abs(lap[strong_edges]))) + 1e-4
        edge_width = float(np.clip((mean_grad / mean_lap) * 2.0, 0.5, 20.0))
    else:
        edge_width = 12.0

    # Strided 4x4 subsample std gives fast local/regional contrast proxy in <0.1ms
    _, std_gray = cv2.meanStdDev(gray[::4, ::4])
    local_contrast = float(std_gray[0, 0])
    return lap_var, tenengrad, edge_density, edge_width, local_contrast


def compute_sharpness_scalars(gray: np.ndarray) -> tuple[float, float, float, float, float]:
    """Compute (laplacian_var, tenengrad, edge_density, edge_width, local_contrast) for grayscale."""
    lap, grad_sq, grad_mag = compute_sharpness_maps(gray)
    return scalars_from_maps(gray, lap, grad_sq, grad_mag)


def extract_classical_features(
    rgb: np.ndarray,
    compute_hf: bool = True,
) -> ClassicalFeatures:
    """Compute all classical sharpness and exposure metrics on a working-scale RGB image."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mean_luma, clip_low_pct, clip_high_pct, dynamic_range = _fast_exposure_stats(gray)
    lap, grad_sq, grad_mag = compute_sharpness_maps(gray, compute_mag=True)
    assert grad_mag is not None
    lap_var, tenengrad, edge_density, edge_width, local_contrast = scalars_from_maps(
        gray, lap, grad_sq, grad_mag, full_detail=True
    )
    hf_ratio = _fft_hf_ratio(gray) if compute_hf else 0.0

    return ClassicalFeatures(
        laplacian_var=lap_var,
        tenengrad=tenengrad,
        edge_density=edge_density,
        edge_width=edge_width,
        hf_ratio=hf_ratio,
        local_contrast=local_contrast,
        clip_low_pct=clip_low_pct,
        clip_high_pct=clip_high_pct,
        mean_luma=mean_luma,
        dynamic_range=dynamic_range,
    )
