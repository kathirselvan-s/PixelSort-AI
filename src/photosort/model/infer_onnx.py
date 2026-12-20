"""ONNX Runtime batched inference wrapper supporting CUDA GPU and CPU."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort

from photosort.model.calibrate import CalibrationParams, apply_temperature_softmax


class OnnxPhotoSortPredictor:
    """Batched predictor backed by ONNX Runtime (CUDA GPU preferred when available)."""

    def __init__(
        self,
        model_path: Path,
        device: str = "auto",
        calibration_path: Path | None = None,
        batch_size: int = 64,
    ) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(
                f"ONNX model not found at {model_path}. Run training/export_onnx.py first."
            )

        self.model_path = model_path
        self.batch_size = max(1, batch_size)
        self.calibration = (
            CalibrationParams.load(calibration_path)
            if calibration_path is not None
            else CalibrationParams()
        )

        available = ort.get_available_providers()
        if device == "cpu":
            providers = ["CPUExecutionProvider"]
        elif device == "cuda":
            if "CUDAExecutionProvider" in available:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            else:
                raise RuntimeError(
                    f"CUDA requested for ONNX Runtime, but available providers are: {available}"
                )
        else:
            # auto
            if "CUDAExecutionProvider" in available:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            else:
                providers = ["CPUExecutionProvider"]

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_opts,
            providers=providers,
        )
        self.active_providers = self.session.get_providers()
        inputs = self.session.get_inputs()
        self.patch_input_name = inputs[0].name
        self.scalar_input_name = inputs[1].name if len(inputs) > 1 else None

    @property
    def using_gpu(self) -> bool:
        return "CUDAExecutionProvider" in self.active_providers

    def predict_logits(
        self,
        patches: np.ndarray,
        classical_feats: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run batched ONNX inference on (N, 4, 224, 224) patches and (N, 10) scalars."""
        n = patches.shape[0]
        if n == 0:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

        sharp_chunks: list[np.ndarray] = []
        exp_chunks: list[np.ndarray] = []

        for start in range(0, n, self.batch_size):
            end = min(n, start + self.batch_size)
            batch_p = np.ascontiguousarray(patches[start:end], dtype=np.float32)
            batch_f = np.ascontiguousarray(classical_feats[start:end], dtype=np.float32)
            feed = {self.patch_input_name: batch_p}
            if self.scalar_input_name is not None:
                feed[self.scalar_input_name] = batch_f
            s_out, e_out = self.session.run(None, feed)
            sharp_chunks.append(s_out)
            exp_chunks.append(e_out)

        return np.concatenate(sharp_chunks, axis=0), np.concatenate(exp_chunks, axis=0)

    def predict_probs(
        self,
        patches: np.ndarray,
        classical_feats: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return temperature-scaled probability distributions (sharpness, exposure)."""
        s_logits, e_logits = self.predict_logits(patches, classical_feats)
        s_probs = apply_temperature_softmax(s_logits, self.calibration.sharp_temperature)
        e_probs = apply_temperature_softmax(e_logits, self.calibration.exposure_temperature)
        return s_probs, e_probs
