# Automated Photo Sorting & Classification System (`PhotoSort`)

<p align="center">
  <strong>Hybrid Classical Computer Vision + GPU-Accelerated ONNX Deep Learning CLI for Automated Photo Culling</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/PyTorch-2.6%20CUDA%2012.4-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch CUDA" />
  <img src="https://img.shields.io/badge/ONNX%20Runtime-GPU%201.23-005CED?style=flat-square&logo=onnx&logoColor=white" alt="ONNX Runtime GPU" />
  <img src="https://img.shields.io/badge/OpenCV-5.1-5C3EE8?style=flat-square&logo=opencv&logoColor=white" alt="OpenCV" />
  <img src="https://img.shields.io/badge/CLI-Typer%20%2B%20Rich-009688?style=flat-square" alt="Typer CLI" />
  <img src="https://img.shields.io/badge/Phase-1%20(v0.1.0)-2EA44F?style=flat-square" alt="Phase 1 v0.1.0" />
</p>

---

**PhotoSort** automatically analyzes large folders of photos and sorts them into structured, non-destructive output buckets—separating sharp keepers from soft shots, heavy motion/defocus blur, overexposure, underexposure, and borderline frames that deserve human review—while generating detailed `CSV`, `JSON`, and text audit reports explaining every decision.

```text
<output>/
├── 01_clear/                  # High-confidence sharp & well-exposed keepers
├── 02_slightly_blurry/        # Mildly soft frames (usable at web/small sizes)
├── 03_defects/
│   ├── blurry/                # Heavy defocus / motion blur
│   ├── overexposed/           # Blown highlights
│   └── underexposed/          # Crushed shadows / severe underexposure
├── 04_needs_review/           # Low calibrated confidence (safety net)
├── report.csv                 # Per-image features, scores, bucket & cascade path
├── report.json                # Full run manifest (supports `photosort undo` & `--resume`)
└── run_summary.txt            # Bucket counts, cascade split & per-stage timings
```

---

## Table of Contents

- [Core Design Principles](#core-design-principles)
- [How It Works (End-to-End Flow)](#how-it-works-end-to-end-flow)
- [Algorithms Explained](#algorithms-explained)
- [Tech Stack, Libraries & Tools](#tech-stack-libraries--tools)
- [Measured Benchmarks & Ablation Results](#measured-benchmarks--ablation-results)
- [Repository Structure](#repository-structure)
- [Setup (Workspace-Isolated Environment)](#setup-workspace-isolated-environment)
- [CLI Usage & Examples](#cli-usage--examples)
- [Configuration Presets & Thresholds](#configuration-presets--thresholds)
- [Training, Calibration & ONNX Export](#training-calibration--onnx-export)
- [Testing](#testing)
- [Roadmap (v1.1 & Phase 2)](#roadmap-v11--phase-2)

---

## Core Design Principles

1. **Never Squash Blur Away:** Resizing a 24 MP photo straight to `224×224` smooths out the high-frequency blur signal. PhotoSort normalizes images to a consistent `1024px` working scale and feeds native-resolution `224×224` patches into the CNN.
2. **Protect Intentional Bokeh & Portraits:** A global blur score wrongly penalizes shallow depth-of-field portraits (sharp subject, creamy blurred background). PhotoSort scores a `3×3` tile grid and aggregates the **top salient/center-weighted tiles** (`top_tile_ratio`).
3. **Two-Stage Speed + Accuracy Cascade:** Obvious sharp or severely defective photos are decided instantly in **Stage A** (GPU/OpenCV classical metrics); only the ambiguous band (`~24%`) goes to **Stage B** (batched 4-channel CNN via ONNX Runtime CUDA).
4. **Two-Head Problem Framing + Configurable Rules:** The neural network predicts **sharpness** (`sharp`, `soft`, `blurry`) and **exposure** (`ok`, `under`, `over`) independently, and a YAML rule engine maps them to folders—so strictness presets (`strict`, `balanced`, `lenient`) work without retraining.
5. **Non-Destructive by Default:** Uses filesystem **hardlinks** (`--mode link`) or copies (`--mode copy`) so originals are never altered, with `--dry-run`, `--resume`, and `photosort undo --manifest report.json`.

---

## How It Works (End-to-End Flow)

```mermaid
flowchart TD
    A["Input Photo Folder"] --> B["1. Parallel Scanner<br/>(blake2b hash + EXIF orientation)"]
    B --> C["2. Fast Reduced Decode<br/>(Pillow JPEG draft() + OpenCV, 1024px scale)"]
    C --> D["3. Stage A: Classical Metrics + 3x3 Tiling<br/>(CUDA F.conv2d batch or OpenCV CPU fallback)"]
    D -->|"Confident Clear / Defect (~76%)"| G["5. Rule-Based Decision Engine<br/>(Thresholds + Calibrated Confidence)"]
    D -->|"Ambiguous Band (~24%)"| E["4. Stage B: Salient Patch Extraction<br/>(224x224 RGB + Sobel/Laplacian Edge Channel + 10 Scalars)"]
    E --> F["ONNX Runtime Batched Inference<br/>(MobileNetV3-Small Hybrid + Temperature Scaling)"]
    F --> G
    G -->|"Low Confidence"| R["04_needs_review/"]
    G -->|"High Confidence"| H["6. Non-Destructive Router<br/>(hardlink / copy / move / dry-run)"]
    H --> I["01_clear | 02_slightly_blurry | 03_defects/*"]
    H --> J["7. Reporter<br/>(report.csv, report.json, run_summary.txt)"]
```

### Step-by-Step Pipeline Execution

1. **Scan (`scanner.py`):** Discovers `.jpg`, `.jpeg`, `.png`, `.tif`, `.tiff`, `.webp`, `.bmp` files in parallel (`ThreadPoolExecutor`), reads EXIF orientation tags (`274`) without decoding pixels, and computes fast deterministic `blake2b` content hashes (used for `--resume` and collision-safe naming). Corrupt/unreadable files are caught and logged without crashing the run.
2. **Reduced-Size Decode (`decode.py`):** Uses Pillow's DCT `img.draft("RGB", (1024, 1024))` for fast reduced-scale JPEG decoding (or `cv2.imdecode` for PNG/TIFF/WebP), applies EXIF transpose, and resizes the long side to `1024px` (`cv2.INTER_AREA`).
3. **Stage A — Classical Metrics & Bokeh-Safe Tiling (`gpu_stage_a.py` / `features.py` / `tiling.py`):**
   - When CUDA is active, transfers `uint8` batches (`batch_size=24`) to the GPU and executes exact OpenCV-equivalent `3×3` Laplacian (`[[2,0,2],[0,-8,0],[2,0,2]]`) and Sobel kernels via `torch.nn.functional.conv2d` in a single GPU→CPU sync per batch (falling back to single-pass GIL-free OpenCV on CPU).
   - Scores a `3×3` tile grid weighted toward the image center and high-contrast regions (`salience_score`), taking the top `35%` tiles (`aggregate_tile_sharpness`).
   - Confidently razor-sharp images, heavily blurred images, or severely under/overexposed images short-circuit immediately (`decided_by = "stage_a"`).
4. **Stage B — Hybrid 4-Channel ONNX CNN (`cascade.py` / `model/infer_onnx.py`):**
   - Ambiguous images extract up to `2` top-salient `224×224` patches consisting of normalized **RGB + Edge channel** (`4×224×224`) alongside the image's **10 normalized classical scalars** (`10-D` late-fusion vector).
   - Patches are batched through `artifacts/photosort_hybrid.onnx` using ONNX Runtime (`CUDAExecutionProvider` on GPU or `CPUExecutionProvider` on CPU) and weighted-averaged back to image-level logits.
5. **Calibration & Decision Engine (`model/calibrate.py` / `decision.py`):**
   - Applies learned softmax temperatures (`T_sharp = 0.350`, `T_exposure = 0.365`) for calibrated confidence scores.
   - Maps `(sharpness_probs, exposure_probs, confidence)` against the active YAML thresholds (`strict`, `balanced`, `lenient`). Uncertain predictions fall safely into `04_needs_review/`.
6. **Non-Destructive Routing & Reporting (`router.py` / `report.py`):**
   - Creates the sorted directory tree via hardlinks (`os.link`, falling back to symlink/copy across volumes), copies, or moves—or logs planned actions under `--dry-run`.
   - Writes `report.csv`, `report.json` (complete run manifest for `undo` and `--resume`), and `run_summary.txt`.

---

## Algorithms Explained

### 1. Classical Image Quality Metrics (`features.py` & `gpu_stage_a.py`)
| Metric | Formula / Method | What It Captures |
| --- | --- | --- |
| **Laplacian Variance** | $\text{Var}(\nabla^2 I)$ using $3\times 3$ discrete Laplacian (`ksize=3`) | Second-derivative edge sharpness; drops sharply with defocus or motion blur |
| **Tenengrad** | $\text{Mean}(G_x^2 + G_y^2)$ via $3\times 3$ Sobel gradients | Total gradient energy across directional edges |
| **Edge Density** | Fraction of pixels with $\sqrt{G_x^2 + G_y^2} > 45.0$ | Proportion of strong structural edges in the frame |
| **Edge Width Proxy** | $\text{clip}\!\left(2 \cdot \frac{\text{mean}(|\nabla I|_{\text{strong}})}{\text{mean}(|\nabla^2 I|_{\text{strong}})}, 0.5, 20.0\right)$ | Blur widens edge transition skirts relative to Laplacian peaks |
| **FFT High-Frequency Ratio** | 2D DFT energy outside the central low-frequency radius on $128\times 128$ gray | Distinguishes crisp micro-detail from low-pass blurred spectra |
| **Local Contrast** | Subsampled grayscale standard deviation (`[::4, ::4]`) | Regional tonal contrast |
| **Exposure Clipping & Luma** | `% pixels <= 8` (`clip_low_pct`), `% pixels >= 247` (`clip_high_pct`), `mean_luma`, `P99 - P1` (`dynamic_range`) | Detects crushed shadows, blown highlights, and low dynamic range |

### 2. Bokeh-Safe Salience Tile Aggregation (`tiling.py`)
Instead of averaging blur across the whole frame, each `3×3` tile $t$ receives a center-weighted salience score:
$$\text{salience}(t) = \Big(0.45\ln(1 + \text{LapVar}_t) + 0.35\ln(1 + \text{Tenengrad}_t) + 0.20\frac{\text{Contrast}_t}{25}\Big)\cdot\Big(1 - w_c \frac{d_t}{d_{\max}}\Big)$$
Stage A aggregates only the top `35%` most salient tiles, and Stage B crops `224×224` patches centered on those top salient tiles—keeping sharp-subject/blurry-background portraits in `01_clear/`.

### 3. Hybrid Two-Head CNN Architecture (`model/net.py`)
- **Visual Backbone:** `mobilenet_v3_small` (ImageNet-1K pretrained). The first `Conv2d` layer is expanded from `3` to **`4` input channels** (RGB + normalized Sobel/Laplacian edge channel), with channel 4 weights initialized to the mean of the pretrained RGB weights.
- **Late Fusion Branch:** Projects the `10-D` log/range-scaled classical feature vector through a `10 → 64 → 64` MLP (`LayerNorm` + `SiLU`) and concatenates it with the `256-D` projected visual embedding (`320-D` fused representation).
- **Dual Classification Heads:**
  - `sharpness_head`: `320 → 128 → 3` (`sharp`, `soft`, `blurry`)
  - `exposure_head`: `320 → 96 → 3` (`ok`, `under`, `over`)
- **Ordinal-Aware Sharpness Loss (`OrdinalSharpnessLoss`):** Combines label-smoothed Cross-Entropy (`label_smoothing=0.05`) with a Smooth-L1 penalty on the expected ordinal rank $\sum_{k=0}^{2} k \cdot P(y=k)$, penalizing severe `sharp ↔ blurry` errors more than adjacent `sharp ↔ soft` boundary errors.

### 4. Temperature Scaling Calibration (`model/calibrate.py`)
Validation logits are scaled by scalar temperatures $T_{\text{sharp}}, T_{\text{exp}} \in [0.35, 5.0]$ optimized via L-BFGS to minimize Negative Log-Likelihood (NLL), lowering Expected Calibration Error (ECE) so `confidence_min` thresholding accurately routes ambiguous images to `04_needs_review/`.

### 5. Synthetic Degradation Pipeline (`training/synth_degrade.py`)
Generates multi-frequency sharp scenes (including intentional bokeh scenes with sharp central foregrounds and blurred backgrounds) and applies graded **Gaussian blur**, **circular disk defocus kernels**, **angled linear motion-blur kernels**, **gamma/gain exposure shifts**, **sensor noise**, and **JPEG compression**—strictly split by `source_id` (`70% train / 15% val / 15% test`) to prevent data leakage.

---

## Tech Stack, Libraries & Tools

| Category | Library / Tool | Version Installed | Role in Project |
| --- | --- | --- | --- |
| **Deep Learning & GPU** | `torch` / `torchvision` | `2.6.0+cu124` / `0.21.0+cu124` | Mixed-precision (`AMP`) GPU training, `MobileNetV3-Small` backbone, CUDA `F.conv2d` Stage A |
| **Model Serving** | `onnx` / `onnxruntime-gpu` | `1.23.2` / `1.23.2` | Opset-17 graph export & batched `CUDAExecutionProvider` / `CPUExecutionProvider` inference |
| **Computer Vision** | `opencv-python` / `pillow` | `5.1.0.95` / `12.3.0` | Fast JPEG `draft()` decode, EXIF transpose, Laplacian/Sobel/DFT, synthetic degradation kernels |
| **Numerical & ML** | `numpy` / `scipy` / `scikit-learn` | `2.2.6` / `1.15.3` / `1.7.2` | Tensor preparation, macro-F1, confusion matrices, classification reports |
| **Augmentation & Backbones** | `timm` / `albumentations` | `1.0.32` / `2.0.8` | Vision utilities & training support |
| **CLI & Config** | `typer` / `rich` / `pydantic` / `pyyaml` | `0.29.1` / `15.0.0` / `2.14.4` / `6.0.5` | Subcommands, progress bars, tables, typed YAML preset validation |
| **Quality & Dev** | `pytest` / `ruff` / `mypy` | `9.2.0` / `0.17.8` / `2.5.0` | Unit & CLI integration tests, linting, static type checking |

---

## Measured Benchmarks & Ablation Results

All metrics below were measured directly on this project's **NVIDIA GeForce RTX 4050 Laptop GPU (6,141 MiB VRAM)**.

### 1. Ablation Study (`270` Held-Out Test Images — `data/synth/gold_test.csv`)

| Configuration | Macro-F1 | Keeper Loss (`clear → defects`) | Heavy-Blur Leakage (`blurry → clear`) | Needs Review | Stage A / B Split | Throughput |
| --- | ---: | ---: | ---: | ---: | :---: | ---: |
| `classical_baseline` (Stage A only) | `0.6520` | `0.00%` | `19.35%` | `14.07%` | `100% / 0%` | `182.15 img/s` |
| `rgb_only_cnn_everywhere` (3-ch CNN) | `0.6911` | `0.00%` | `0.00%` | `8.89%` | `0% / 100%` | `132.49 img/s` |
| `rgb_edge_cnn_everywhere` (4-ch RGB+Edge) | `0.7959` | `0.00%` | `0.00%` | `10.74%` | `0% / 100%` | `163.06 img/s` |
| `hybrid_cnn_everywhere` (4-ch + Fusion) | `0.6817` | `0.00%` | `0.00%` | `4.44%` | `0% / 100%` | `164.37 img/s` |
| **`hybrid_cascade` (Stage A + Stage B GPU)** | **`0.9195`** | **`0.00%`** | **`0.00%`** | **`0.74%`** | **`75.9% / 24.1%`** | **`223.99 img/s`** |

- **Calibration (Validation Set):** `T_sharp = 0.350` (ECE `0.04265 → 0.00373`), `T_exposure = 0.365` (ECE `0.03030 → 0.00004`).
- **Key Takeaway:** Adding the 4th edge channel boosts CNN-only macro-F1 by `+10.48%` (`0.6911 → 0.7959`), and combining fast Stage A filtering with Stage B Hybrid CNN achieves **`0.9195` macro-F1** with **`0.00%` keeper loss** and **`0.00%` heavy-blur leakage**.

### 2. Throughput & Real-Photo Shoot Run

| Benchmark / Run | Images | Analysis Time | Throughput | Projected 5,000 Images | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **Synthetic Benchmark (`photosort benchmark --device cuda`)** | `1,800` | `8.707s` | **`206.7 img/s`** | **`24.19s`** (Target: `≤ 30s`) | Scan `0.72s` + Decode `2.62s` + Classify `5.37s` |
| **Synthetic Full Run (`--mode link --device cuda`)** | `1,800` | `9.15s` | `196.6 img/s` | — | Total `10.82s` incl. hardlink routing & reports |
| **Real Photo Folder Run (`photos/` → `output/`)** | `431` | `13.05s` | `33.0 img/s` | — | Stage A `350` / Stage B `81`; Classify took `2.25s`, Decode of full camera JPEGs took `10.40s` |

Real shoot (`431` photos) distribution: `364` clear, `11` slightly_blurry, `10` blurry, `6` overexposed, `3` underexposed, `37` needs_review (`8.6%`), `0` errors.

---

## Repository Structure

```text
Automated Photo Sorting & Classification System/
├── pyproject.toml                  # Package metadata, dependencies & tool config
├── README.md                       # Project documentation
├── configs/
│   ├── default.yaml                # Balanced preset & Stage A/B thresholds
│   ├── strict.yaml                 # Stricter sharpness/clipping bounds
│   └── lenient.yaml                # More permissive keeper thresholds
├── scripts/
│   └── env.ps1                     # Routes .venv, pip, torch, HF & tmp caches to O:\
├── src/photosort/
│   ├── __init__.py                 # Local cache & Windows CUDA DLL initialization
│   ├── config.py                   # Pydantic models + layered YAML preset loader
│   ├── scanner.py                  # Parallel directory scan, blake2b hash & EXIF reader
│   ├── decode.py                   # Parallel reduced-size JPEG draft() & OpenCV decode
│   ├── features.py                 # Classical sharpness/exposure scalars & edge channel
│   ├── tiling.py                   # 3x3 salience tiling, bokeh aggregation & 4ch patches
│   ├── gpu_stage_a.py              # CUDA batched F.conv2d Stage A feature/tile engine
│   ├── cascade.py                  # Stage A -> Stage B routing & batch aggregation
│   ├── decision.py                 # Configurable rule engine -> output buckets
│   ├── router.py                   # Hardlink/symlink/copy/move, dry-run, resume, undo
│   ├── report.py                   # Writes report.csv, report.json & run_summary.txt
│   ├── pipeline.py                 # End-to-end chunked orchestrator
│   ├── cli.py                      # Typer CLI (run, explain, eval, benchmark, undo)
│   └── model/
│       ├── net.py                  # HybridPhotoQualityNet + OrdinalSharpnessLoss
│       ├── calibrate.py            # L-BFGS temperature scaling & ECE calculation
│       └── infer_onnx.py           # Batched ONNX Runtime GPU/CPU predictor
├── training/
│   ├── synth_degrade.py            # Synthetic scene & graded blur/exposure generator
│   ├── dataset.py                  # PyTorch dataset with safe geometric augmentations
│   ├── train.py                    # CUDA AMP training loop & automatic calibration
│   ├── export_onnx.py              # ONNX opset-17 exporter & numerical parity check
│   └── eval.py                     # Ablation & cascade evaluation runner
├── tests/
│   ├── test_features_and_tiling.py
│   ├── test_decision_and_cascade.py
│   ├── test_model_and_onnx.py
│   └── test_router_and_cli.py
├── docs/
│   └── model_card.md               # Model architecture, splits, metrics & limitations
└── artifacts/
    ├── photosort_hybrid.onnx       # Production hybrid ONNX model
    ├── photosort_hybrid.pt         # PyTorch checkpoint
    ├── calibration.json            # Calibrated temperatures & ECE metrics
    └── eval_results.json           # Measured ablation results
```

---

## Setup (Workspace-Isolated Environment)

All packages, virtual environments, caches, and temporary files are isolated inside the project root (`O:\Project\Automated Photo Sorting & Classification System`) so zero space is consumed on `C:\`:

```powershell
# 1. Source local environment variables (.cache/, .tmp/)
. .\scripts\env.ps1

# 2. (If setting up fresh) Create .venv and install CUDA PyTorch + dependencies
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

---

## CLI Usage & Examples

```powershell
. .\scripts\env.ps1

# Sort a shoot folder using GPU acceleration and safe hardlinks (default)
.\.venv\Scripts\photosort.exe run --input ".\photos" --output ".\output" --mode link --preset balanced --device cuda

# Dry-run preview (generates reports without linking/copying files)
.\.venv\Scripts\photosort.exe run --input ".\photos" --output ".\output" --dry-run

# Resume an interrupted run (skips already-processed content hashes in report.json)
.\.venv\Scripts\photosort.exe run --input ".\photos" --output ".\output" --resume

# Inspect per-tile Laplacian/Tenengrad heatmap & decision reason for a single image
.\.venv\Scripts\photosort.exe explain ".\photos\sample.jpg"

# Evaluate against a ground-truth CSV (columns: path,bucket)
.\.venv\Scripts\photosort.exe eval --gold ".\data\synth\gold_test.csv" --device cuda

# Profile per-stage throughput and project 5,000-image analysis runtime
.\.venv\Scripts\photosort.exe benchmark --input ".\data\synth\images" --device cuda

# Undo a previous run (moves files back or deletes created links/copies)
.\.venv\Scripts\photosort.exe undo --manifest ".\output\report.json"
```

---

## Configuration Presets & Thresholds

Use `--preset strict | balanced | lenient` or supply `--config custom.yaml`.

| Parameter | `strict` | `balanced` (`default.yaml`) | `lenient` | Purpose |
| --- | ---: | ---: | ---: | --- |
| `stage_a_sharp_laplacian_min` | `1050.0` | `750.0` | `500.0` | Stage A confident sharp Laplacian floor |
| `stage_a_sharp_tenengrad_min` | `1900.0` | `1400.0` | `950.0` | Stage A confident sharp Tenengrad floor |
| `stage_a_blurry_laplacian_max` | `40.0` | `25.0` | `15.0` | Stage A confident blurry Laplacian ceiling |
| `sharp_min` | `0.80` | `0.70` | `0.58` | Minimum `sharpness_score` for `01_clear` |
| `slight_min` | `0.50` | `0.40` | `0.30` | Minimum `sharpness_score` for `02_slightly_blurry` |
| `confidence_min` | `0.68` | `0.60` | `0.52` | Minimum calibrated confidence (else `04_needs_review`) |
| `under_clip_pct` / `over_clip_pct` | `0.18` / `0.15` | `0.25` / `0.20` | `0.35` / `0.28` | Shadow/highlight clipping defect thresholds |

---

## Training, Calibration & ONNX Export

```powershell
. .\scripts\env.ps1

# 1. Generate synthetic graded dataset (or pass --source-dir <real_sharp_photos>)
.\.venv\Scripts\python.exe -m training.synth_degrade --out-dir data/synth --num-sources 300 --variants 6 --seed 42

# 2. Train hybrid CNN on CUDA GPU with mixed precision & fit temperature calibration
.\.venv\Scripts\python.exe -m training.train --manifest data/synth/manifest.csv --variant hybrid --epochs 15 --batch-size 32 --device cuda

# 3. Export PyTorch checkpoint to ONNX & verify CUDAExecutionProvider parity
.\.venv\Scripts\python.exe -m training.export_onnx --checkpoint artifacts/photosort_hybrid.pt --output artifacts/photosort_hybrid.onnx

# 4. Run full ablation & cascade comparison
.\.venv\Scripts\python.exe -m training.eval --gold data/synth/gold_test.csv --device cuda
```

---

## Testing

```powershell
. .\scripts\env.ps1
.\.venv\Scripts\python.exe -m pytest -v
```

Covers classical vs. blurred/exposed feature separation, bokeh-portrait tile protection, rule-engine bucket mapping, error-resilient decode handling, all 3 model variants + ordinal loss + calibration round-trip, dry-run/copy/resume/undo routing, and CLI end-to-end execution (`9 passed`).

---

## Roadmap (v1.1 & Phase 2)

- **v1.1:** Embedded RAW preview extraction (`.CR2`, `.NEF`, `.ARW`), HEIC support, high-ISO noise vs. blur separation, and face/eye-region priority weighting.
- **Phase 2:** FastAPI backend + PostgreSQL job/prediction/feedback tables + dark-themed Web UI with sharpness heatmap overlay, 100% zoom loupe, and human-in-the-loop review (`K`/`R`/`S` hotkeys) feeding continuous retraining.
