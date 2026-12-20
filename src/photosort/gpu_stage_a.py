"""CUDA-accelerated batched Stage A classical metrics & tile scoring."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from photosort.decode import DecodedImage
from photosort.features import ClassicalFeatures
from photosort.tiling import TileScore

# Exact OpenCV cv2.Laplacian(..., ksize=3) kernel: [[2,0,2],[0,-8,0],[2,0,2]]
_LAPLACIAN_KERNEL = torch.tensor(
    [[[[2.0, 0.0, 2.0], [0.0, -8.0, 0.0], [2.0, 0.0, 2.0]]]],
    dtype=torch.float32,
)
_SOBEL_X_KERNEL = torch.tensor(
    [[[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]]],
    dtype=torch.float32,
)
_SOBEL_Y_KERNEL = torch.tensor(
    [[[[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]]],
    dtype=torch.float32,
)
_LUMA_WEIGHTS = torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32).view(1, 3, 1, 1)


def compute_stage_a_gpu_batch(
    decoded_images: list[DecodedImage],
    grid: tuple[int, int] = (3, 3),
    center_weight_strength: float = 0.35,
    batch_size: int = 24,
) -> dict[int, tuple[ClassicalFeatures, list[TileScore]]]:
    """Compute Stage A ClassicalFeatures and TileScores in GPU batches grouped by (H, W)."""
    device = torch.device("cuda")
    lap_k = _LAPLACIAN_KERNEL.to(device)
    sx_k = _SOBEL_X_KERNEL.to(device)
    sy_k = _SOBEL_Y_KERNEL.to(device)
    luma_w = _LUMA_WEIGHTS.to(device)

    shape_groups: dict[tuple[int, int], list[int]] = defaultdict(list)
    for idx, item in enumerate(decoded_images):
        if item.error is None and item.rgb is not None:
            h, w = item.rgb.shape[:2]
            shape_groups[(h, w)].append(idx)

    outputs: dict[int, tuple[ClassicalFeatures, list[TileScore]]] = {}
    rows, cols = grid

    with torch.no_grad():
        for (h, w), indices in shape_groups.items():
            cy_img, cx_img = h / 2.0, w / 2.0
            max_dist = float(np.hypot(cy_img, cx_img) + 1e-6)
            tile_bounds: list[tuple[int, int, int, int, int, int, float]] = []
            for r in range(rows):
                y0 = int(round(r * h / rows))
                y1 = int(round((r + 1) * h / rows))
                for c in range(cols):
                    x0 = int(round(c * w / cols))
                    x1 = int(round((c + 1) * w / cols))
                    if y1 <= y0 or x1 <= x0:
                        continue
                    ty = (y0 + y1) / 2.0
                    tx = (x0 + x1) / 2.0
                    dist = float(np.hypot(ty - cy_img, tx - cx_img) / max_dist)
                    cw = float(1.0 - center_weight_strength * dist)
                    tile_bounds.append((r, c, y0, y1, x0, x1, cw))

            for start in range(0, len(indices), batch_size):
                chunk_idx = indices[start : start + batch_size]
                arr = np.stack([decoded_images[i].rgb for i in chunk_idx], axis=0)
                # Transfer uint8 (1 byte/px) to GPU first, then cast to float32 on GPU
                t_rgb = torch.from_numpy(arr).to(device=device, non_blocking=True).float()
                t_nchw = t_rgb.permute(0, 3, 1, 2)
                gray = torch.round(torch.sum(t_nchw * luma_w, dim=1, keepdim=True))

                mean_luma = gray.mean(dim=(1, 2, 3))
                clip_low = (gray <= 8.0).float().mean(dim=(1, 2, 3))
                clip_high = (gray >= 247.0).float().mean(dim=(1, 2, 3))

                gray_sub = gray[:, 0, ::8, ::8].reshape(len(chunk_idx), -1)
                g_min, g_max = torch.aminmax(gray_sub, dim=1)
                dyn_range = torch.clamp((g_max - g_min) * 0.96, min=0.0)

                gray_pad = F.pad(gray, (1, 1, 1, 1), mode="reflect")
                lap = F.conv2d(gray_pad, lap_k)
                gx = F.conv2d(gray_pad, sx_k)
                gy = F.conv2d(gray_pad, sy_k)
                grad_sq = gx * gx + gy * gy
                grad_mag = torch.sqrt(grad_sq)

                lap_var = lap.var(dim=(1, 2, 3), unbiased=False)
                tenengrad = grad_sq.mean(dim=(1, 2, 3))
                strong = grad_mag > 45.0
                edge_density = strong.float().mean(dim=(1, 2, 3))

                strong_f = strong.float()
                strong_cnt = strong_f.sum(dim=(1, 2, 3))
                mean_grad_s = (grad_mag * strong_f).sum(dim=(1, 2, 3)) / strong_cnt.clamp(min=1.0)
                mean_lap_s = (lap.abs() * strong_f).sum(dim=(1, 2, 3)) / strong_cnt.clamp(min=1.0) + 1e-4
                edge_width = torch.where(
                    strong_cnt > 0,
                    torch.clamp((mean_grad_s / mean_lap_s) * 2.0, 0.5, 20.0),
                    torch.full_like(strong_cnt, 12.0),
                )
                local_contrast = gray[:, :, ::4, ::4].std(dim=(1, 2, 3), unbiased=False)

                # Stack all per-tile stats on GPU and transfer ONCE to CPU
                t_lv_list, t_tn_list, t_lc_list = [], [], []
                for _, _, y0, y1, x0, x1, _ in tile_bounds:
                    t_lv_list.append(lap[:, 0, y0:y1, x0:x1].var(dim=(1, 2), unbiased=False))
                    t_tn_list.append(grad_sq[:, 0, y0:y1, x0:x1].mean(dim=(1, 2)))
                    t_lc_list.append(gray[:, 0, y0:y1:4, x0:x1:4].std(dim=(1, 2), unbiased=False))

                # Single GPU->CPU sync per batch
                scalars_gpu = torch.stack(
                    [
                        lap_var,
                        tenengrad,
                        edge_density,
                        edge_width,
                        local_contrast,
                        clip_low,
                        clip_high,
                        mean_luma,
                        dyn_range,
                    ],
                    dim=1,
                )
                tiles_gpu = torch.stack(
                    [
                        torch.stack(t_lv_list, dim=1),
                        torch.stack(t_tn_list, dim=1),
                        torch.stack(t_lc_list, dim=1),
                    ],
                    dim=2,
                )  # (B, T, 3)
                scalars_np = scalars_gpu.cpu().numpy()
                tiles_np = tiles_gpu.cpu().numpy()

                for b_i, orig_idx in enumerate(chunk_idx):
                    s_row = scalars_np[b_i]
                    feats = ClassicalFeatures(
                        laplacian_var=float(s_row[0]),
                        tenengrad=float(s_row[1]),
                        edge_density=float(s_row[2]),
                        edge_width=float(s_row[3]),
                        hf_ratio=0.0,
                        local_contrast=float(s_row[4]),
                        clip_low_pct=float(s_row[5]),
                        clip_high_pct=float(s_row[6]),
                        mean_luma=float(s_row[7]),
                        dynamic_range=float(s_row[8]),
                    )
                    tiles: list[TileScore] = []
                    for t_i, (r, c, y0, y1, x0, x1, cw) in enumerate(tile_bounds):
                        t_lv = float(tiles_np[b_i, t_i, 0])
                        t_tn = float(tiles_np[b_i, t_i, 1])
                        t_lc = float(tiles_np[b_i, t_i, 2])
                        salience = (
                            np.log1p(t_lv) * 0.45
                            + np.log1p(t_tn) * 0.35
                            + (t_lc / 25.0) * 0.20
                        ) * cw
                        tiles.append(
                            TileScore(
                                row=r,
                                col=c,
                                y0=y0,
                                y1=y1,
                                x0=x0,
                                x1=x1,
                                laplacian_var=t_lv,
                                tenengrad=t_tn,
                                edge_density=0.0,
                                local_contrast=t_lc,
                                center_weight=cw,
                                salience_score=float(salience),
                            )
                        )
                    outputs[orig_idx] = (feats, tiles)

    return outputs
