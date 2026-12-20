"""GPU mixed-precision training and temperature-scaling calibration script."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

import photosort  # noqa: F401 - sets local .cache paths and Windows CUDA DLL paths
from photosort.model.calibrate import (
    CalibrationParams,
    apply_temperature_softmax,
    compute_ece,
    fit_temperature,
)
from photosort.model.net import HybridPhotoQualityNet, OrdinalSharpnessLoss
from training.dataset import PhotoQualityDataset

VARIANT_FLAGS = {
    "rgb_only": (False, False),
    "rgb_edge": (True, False),
    "hybrid": (True, True),
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> dict:
    model.eval()
    s_logits_list, e_logits_list = [], []
    s_labels_list, e_labels_list = [], []

    with torch.no_grad():
        for patches, scalars, s_lbl, e_lbl in loader:
            patches = patches.to(device, non_blocking=True)
            scalars = scalars.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                s_log, e_log = model(patches, scalars)
            s_logits_list.append(s_log.float().cpu().numpy())
            e_logits_list.append(e_log.float().cpu().numpy())
            s_labels_list.append(s_lbl.numpy())
            e_labels_list.append(e_lbl.numpy())

    s_logits = np.concatenate(s_logits_list, axis=0)
    e_logits = np.concatenate(e_logits_list, axis=0)
    s_labels = np.concatenate(s_labels_list, axis=0)
    e_labels = np.concatenate(e_labels_list, axis=0)

    s_preds = np.argmax(s_logits, axis=1)
    e_preds = np.argmax(e_logits, axis=1)
    s_f1 = float(f1_score(s_labels, s_preds, average="macro", zero_division=0))
    e_f1 = float(f1_score(e_labels, e_preds, average="macro", zero_division=0))

    return {
        "sharp_f1": s_f1,
        "exposure_f1": e_f1,
        "combined_f1": 0.5 * (s_f1 + e_f1),
        "s_logits": s_logits,
        "e_logits": e_logits,
        "s_labels": s_labels,
        "e_labels": e_labels,
    }


def train_model(
    manifest_path: Path,
    artifacts_dir: Path,
    variant: str = "hybrid",
    epochs: int = 18,
    batch_size: int = 32,
    lr: float = 4e-4,
    patience: int = 5,
    seed: int = 42,
    device_arg: str = "auto",
    pretrained: bool = True,
) -> Path:
    set_seed(seed)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)
    use_amp = device.type == "cuda"

    use_edge, use_fusion = VARIANT_FLAGS[variant]
    print(f"Training variant={variant} (edge={use_edge}, late_fusion={use_fusion}) on device={device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    train_ds = PhotoQualityDataset(manifest_path, split="train", augment=True, seed=seed)
    val_ds = PhotoQualityDataset(manifest_path, split="val", augment=False, seed=seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    model = HybridPhotoQualityNet(
        use_edge_channel=use_edge,
        use_late_fusion=use_fusion,
        pretrained=pretrained,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    sharp_loss_fn = OrdinalSharpnessLoss(label_smoothing=0.05, ordinal_weight=0.35).to(device)
    exp_loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_f1 = -1.0
    best_epoch = -1
    no_improve = 0
    ckpt_path = artifacts_dir / f"photosort_{variant}.pt"
    history: list[dict] = []
    best_val_eval: dict | None = None

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0

        for patches, scalars, s_lbl, e_lbl in train_loader:
            patches = patches.to(device, non_blocking=True)
            scalars = scalars.to(device, non_blocking=True)
            s_lbl = s_lbl.to(device, non_blocking=True)
            e_lbl = e_lbl.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                s_log, e_log = model(patches, scalars)
                loss = sharp_loss_fn(s_log, s_lbl) + 0.85 * exp_loss_fn(e_log, e_lbl)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        val_res = evaluate_loader(model, val_loader, device, use_amp=use_amp)
        avg_loss = running_loss / max(1, n_batches)

        row = {
            "epoch": epoch,
            "train_loss": round(avg_loss, 4),
            "val_sharp_f1": round(val_res["sharp_f1"], 4),
            "val_exposure_f1": round(val_res["exposure_f1"], 4),
            "val_combined_f1": round(val_res["combined_f1"], 4),
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | loss={avg_loss:.4f} | "
            f"val_sharp_f1={val_res['sharp_f1']:.4f} | "
            f"val_exp_f1={val_res['exposure_f1']:.4f} | "
            f"combined={val_res['combined_f1']:.4f}"
        )

        if val_res["combined_f1"] > best_f1:
            best_f1 = val_res["combined_f1"]
            best_epoch = epoch
            no_improve = 0
            best_val_eval = val_res
            torch.save(
                {
                    "variant": variant,
                    "use_edge_channel": use_edge,
                    "use_late_fusion": use_fusion,
                    "model_state_dict": model.state_dict(),
                    "best_val_f1": best_f1,
                    "best_epoch": best_epoch,
                },
                ckpt_path,
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}, f1={best_f1:.4f})")
                break

    train_time = time.perf_counter() - t0

    # Fit temperature scaling on best validation logits
    cal = CalibrationParams()
    if best_val_eval is not None:
        s_logits = best_val_eval["s_logits"]
        e_logits = best_val_eval["e_logits"]
        s_labels = best_val_eval["s_labels"]
        e_labels = best_val_eval["e_labels"]

        s_ece_before = compute_ece(apply_temperature_softmax(s_logits, 1.0), s_labels)
        e_ece_before = compute_ece(apply_temperature_softmax(e_logits, 1.0), e_labels)
        t_sharp = fit_temperature(s_logits, s_labels)
        t_exp = fit_temperature(e_logits, e_labels)
        s_ece_after = compute_ece(apply_temperature_softmax(s_logits, t_sharp), s_labels)
        e_ece_after = compute_ece(apply_temperature_softmax(e_logits, t_exp), e_labels)

        cal = CalibrationParams(
            sharp_temperature=t_sharp,
            exposure_temperature=t_exp,
            ece_sharp_before=round(s_ece_before, 5),
            ece_sharp_after=round(s_ece_after, 5),
            ece_exposure_before=round(e_ece_before, 5),
            ece_exposure_after=round(e_ece_after, 5),
        )
        cal_path = artifacts_dir / (
            "calibration.json" if variant == "hybrid" else f"calibration_{variant}.json"
        )
        cal.save(cal_path)
        print(
            f"Calibration saved to {cal_path}: T_sharp={t_sharp:.3f} "
            f"(ECE {s_ece_before:.4f}->{s_ece_after:.4f}), "
            f"T_exp={t_exp:.3f} (ECE {e_ece_before:.4f}->{e_ece_after:.4f})"
        )

    metrics_path = artifacts_dir / f"train_metrics_{variant}.json"
    metrics_path.write_text(
        json.dumps(
            {
                "variant": variant,
                "device": str(device),
                "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                "train_samples": len(train_ds),
                "val_samples": len(val_ds),
                "best_epoch": best_epoch,
                "best_val_combined_f1": round(best_f1, 4),
                "train_time_sec": round(train_time, 2),
                "calibration": {
                    "sharp_temperature": cal.sharp_temperature,
                    "exposure_temperature": cal.exposure_temperature,
                    "ece_sharp_before": cal.ece_sharp_before,
                    "ece_sharp_after": cal.ece_sharp_after,
                    "ece_exposure_before": cal.ece_exposure_before,
                    "ece_exposure_after": cal.ece_exposure_after,
                },
                "history": history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return ckpt_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PhotoSort hybrid CNN on GPU.")
    parser.add_argument("--manifest", type=Path, default=Path("data/synth/manifest.csv"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--variant", choices=list(VARIANT_FLAGS.keys()), default="hybrid")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    train_model(
        manifest_path=args.manifest,
        artifacts_dir=args.artifacts_dir,
        variant=args.variant,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        seed=args.seed,
        device_arg=args.device,
        pretrained=not args.no_pretrained,
    )


if __name__ == "__main__":
    main()
