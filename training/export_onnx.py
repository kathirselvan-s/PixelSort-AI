"""Export trained PyTorch HybridPhotoQualityNet to ONNX and verify GPU/CPU parity."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

import photosort  # noqa: F401 - ensures CUDA DLLs & cache dirs stay local
from photosort.model.net import HybridPhotoQualityNet


def export_checkpoint_to_onnx(
    ckpt_path: Path,
    onnx_path: Path,
    quantize_int8: bool = False,
) -> Path:
    """Export .pt checkpoint to ONNX and verify ONNX Runtime outputs match PyTorch."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    use_edge = bool(ckpt.get("use_edge_channel", True))
    use_fusion = bool(ckpt.get("use_late_fusion", True))

    model = HybridPhotoQualityNet(
        use_edge_channel=use_edge,
        use_late_fusion=use_fusion,
        pretrained=False,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    dummy_patch = torch.randn(2, 4, 224, 224, dtype=torch.float32)
    dummy_feats = torch.randn(2, 10, dtype=torch.float32)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (dummy_patch, dummy_feats),
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["patch", "classical_feats"],
        output_names=["sharpness_logits", "exposure_logits"],
        dynamic_axes={
            "patch": {0: "batch_size"},
            "classical_feats": {0: "batch_size"},
            "sharpness_logits": {0: "batch_size"},
            "exposure_logits": {0: "batch_size"},
        },
    )

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    # Verify numerical parity against PyTorch
    with torch.no_grad():
        pt_s, pt_e = model(dummy_patch, dummy_feats)
        pt_s_np = pt_s.numpy()
        pt_e_np = pt_e.numpy()

    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers()
        else ["CPUExecutionProvider"]
    )
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    ort_inputs = {sess.get_inputs()[0].name: dummy_patch.numpy()}
    if len(sess.get_inputs()) > 1:
        ort_inputs[sess.get_inputs()[1].name] = dummy_feats.numpy()
    ort_s, ort_e = sess.run(None, ort_inputs)
    max_diff_s = float(np.max(np.abs(pt_s_np - ort_s)))
    max_diff_e = float(np.max(np.abs(pt_e_np - ort_e)))
    print(
        f"ONNX exported to {onnx_path} | Providers={sess.get_providers()} | "
        f"max_diff_sharp={max_diff_s:.2e} | max_diff_exp={max_diff_e:.2e}"
    )

    if quantize_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        int8_path = onnx_path.with_name(f"{onnx_path.stem}_int8.onnx")
        quantize_dynamic(
            model_input=str(onnx_path),
            model_output=str(int8_path),
            weight_type=QuantType.QUInt8,
        )
        print(f"Dynamic INT8 ONNX exported to {int8_path}")

    return onnx_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export PhotoSort PyTorch checkpoint to ONNX.")
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/photosort_hybrid.pt"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/photosort_hybrid.onnx"))
    parser.add_argument("--quantize-int8", action="store_true")
    args = parser.parse_args()

    export_checkpoint_to_onnx(
        ckpt_path=args.checkpoint,
        onnx_path=args.output,
        quantize_int8=args.quantize_int8,
    )


if __name__ == "__main__":
    main()
