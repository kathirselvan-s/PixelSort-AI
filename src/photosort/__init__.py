"""Automated Photo Sorting & Classification System (Phase 1)."""

from __future__ import annotations

import os
from pathlib import Path

__version__ = "0.1.0"


def configure_local_environment() -> None:
    """Ensure model/library caches and Windows CUDA DLL paths stay inside the project workspace."""
    pkg_dir = Path(__file__).resolve().parent
    # src/photosort -> src -> repo_root
    repo_root = pkg_dir.parent.parent
    cache_root = repo_root / ".cache"
    tmp_root = repo_root / ".tmp"

    env_defaults = {
        "TORCH_HOME": str(cache_root / "torch"),
        "HF_HOME": str(cache_root / "huggingface"),
        "TIMM_CACHE_DIR": str(cache_root / "timm"),
        "MPLCONFIGDIR": str(cache_root / "matplotlib"),
        "XDG_CACHE_HOME": str(cache_root / "xdg"),
    }
    for key, value in env_defaults.items():
        if key not in os.environ:
            os.environ[key] = value

    if tmp_root.exists():
        os.environ.setdefault("TEMP", str(tmp_root))
        os.environ.setdefault("TMP", str(tmp_root))

    # Help ONNX Runtime CUDAExecutionProvider locate PyTorch's bundled CUDA/cuDNN DLLs on Windows
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        venv_torch_lib = repo_root / ".venv" / "Lib" / "site-packages" / "torch" / "lib"
        if venv_torch_lib.is_dir():
            try:
                os.add_dll_directory(str(venv_torch_lib))
            except OSError:
                pass
            current_path = os.environ.get("PATH", "")
            if str(venv_torch_lib) not in current_path:
                os.environ["PATH"] = f"{venv_torch_lib};{current_path}"


configure_local_environment()
