<p align="center">
  <img src="docs/assets/depthcore_logo.svg" alt="DepthCore Logo" width="560" />
</p>

# DepthCore

**DepthCore** is a local-first Computer Vision toolkit and Python SDK for monocular depth estimation, relative and metric depth analysis, pinhole camera geometry, RGB-D 3D point cloud generation, temporal video depth consistency, depth-based visual effects, and reproducible benchmarking.

- **Local & Private**: Zero telemetry, zero external image transmission, `trust_remote_code=False` enforced by default, safetensors-first model loading, and configurable file-size/dimension guards.
- **Honest Depth Semantics**: Strict separation between affine-invariant relative inverse depth (disparity) and metric depth in meters, plus explicit labeling of approximate FOV camera intrinsics versus calibrated intrinsics.
- **Hardware-Aware**: Automatic CPU / CUDA selection, FP32 / FP16 / BF16 mixed precision, bounded streaming video buffering via PyAV, and controlled OOM handling with CPU fallback.

---

## Architecture

```mermaid
flowchart LR
    A["Image / Video Input<br/>(PIL, NumPy, PyAV)"] --> B["Image Input Engine<br/>(EXIF, Validation, Patch Resize)"]
    B --> C["DepthEstimator<br/>(CPU / CUDA, FP32 / FP16)"]
    C --> D["DepthResult<br/>(Relative Inverse vs Metric m)"]
    D --> E["DepthRefiner<br/>(Median, Bilateral, Edge-Aware)"]
    D --> F["Relative / Metric Processor<br/>(Normalize, Scale/Shift Align)"]
    E --> G["PointCloudGenerator<br/>(+ CameraIntrinsics)"]
    E --> H["DepthEffects<br/>(Bokeh, Threshold Mask, Fog)"]
    C --> I["VideoDepthProcessor<br/>(+ TemporalDepthFilter)"]
    F --> J["DepthEvaluator & Benchmarks<br/>(NYU Depth V2, Synthetic Geometry)"]
```

---

## Supported Pretrained Models

| Model ID | Architecture | Params | Size | Default Res | Depth Output | Direction Convention | License |
|---|---|---:|---:|---:|---|---|---|
| `depth-anything-v2-small` | DPT + DINOv2-Small (ViT-S/14) | 24.8M | 94.58 MB | 518x518 | Relative inverse | `higher_is_closer` | Apache-2.0 |
| `midas-dpt-swinv2-tiny` | DPT + SwinV2-Tiny-256 (MiDaS v3.1) | 41.8M | 156.17 MB | 256x256 | Relative inverse | `higher_is_closer` | MIT |
| `depth-anything-v2-metric-indoor-small` | DPT + DINOv2-Small (Hypersim) | 24.8M | 94.58 MB | 518x518 | Metric (0–20 m) | `higher_is_farther` | CC-BY-NC-4.0 |
| `depth-anything-v2-metric-outdoor-small` | DPT + DINOv2-Small (VKITTI 2) | 24.8M | 94.58 MB | 518x518 | Metric (0–80 m) | `higher_is_farther` | CC-BY-NC-4.0 |

> **Important:** Relative inverse depth models (`depth-anything-v2-small`, `midas-dpt-swinv2-tiny`) do **not** output physical meters. External reference calibration or scale/shift alignment is required to recover metric distance.

---

## Installation

DepthCore targets **Python 3.10–3.12** on Windows 10/11 x64 and Linux/macOS (tested on **Python 3.12.9**, Windows 11 x64). Model weights are downloaded on first use and are **not** bundled inside the wheel.

### Install from GitHub Release or Repository

```bash
pip install "git+https://github.com/waybe123/DepthCore.git@v1.0.0"
```

With optional dependencies (`open3d`, `onnxruntime`, `dev`):

```bash
pip install "depthcore[dev] @ git+https://github.com/waybe123/DepthCore.git@v1.0.0"
```

For CUDA acceleration on Windows/Linux, install PyTorch with CUDA support matching your driver (tested with `torch==2.14.1+cu126`).

---

## Python SDK Quickstart

```python
from depthcore import (
    CameraIntrinsics,
    DepthEffects,
    DepthEstimator,
    DepthRefiner,
    PointCloudGenerator,
)

# 1. Estimate depth on CUDA (or automatic CPU fallback)
estimator = DepthEstimator(model="depth-anything-v2-small", device="auto")
result = estimator.predict("scene.jpg")

result.save_depth("depth.npy")
result.save_visualization("depth_inferno.png", colormap="inferno")

# 2. Optional edge-aware spatial refinement
refined = DepthRefiner.refine(
    result.depth,
    image=result.image,
    method="edge_aware",
    strength=0.4,
)

# 3. Pinhole camera intrinsics (explicitly tagged approximate if FOV-estimated)
h, w = result.shape
intrinsics = CameraIntrinsics.from_fov(width=w, height=h, fov_x_deg=60.0)

# 4. Generate RGB 3D point cloud (tagged is_metric=False for relative models)
cloud = PointCloudGenerator.from_depth(
    depth=refined,
    image=result.image,
    intrinsics=intrinsics,
    is_metric=result.is_metric,
    stride=2,
)
cloud.save("scene.ply")

# 5. Depth-based background blur
bokeh = DepthEffects.background_blur(
    result.image,
    refined,
    focal_depth=0.25,
    direction=result.direction_convention,
)
estimator.unload()
```

---

## CLI Usage

```bash
depthcore --version
depthcore inspect
depthcore estimate scene.jpg --model depth-anything-v2-small --device auto --output-dir outputs
depthcore refine outputs/scene_depth.npy --image scene.jpg --method edge_aware --output outputs/refined.npy
depthcore pointcloud outputs/refined.npy --image scene.jpg --fov 60 --stride 2 --output outputs/scene.ply
depthcore effects scene.jpg outputs/refined.npy --effect blur --focal-depth 0.25 --output outputs/bokeh.png
depthcore video clip.mp4 --temporal scale_align --resolution 384 --output-video outputs/depth_video.mp4
depthcore batch ./images --output-dir outputs/batch --batch-size 2
depthcore evaluate pred_depth.npy gt_depth.npy --inverse --alignment least_squares_disparity
depthcore benchmark --model depth-anything-v2-small --devices cpu cuda --resolutions 256 384 518
```

---

## Real Results & Visual Comparisons

### RGB-to-Depth & Ground-Truth Error Heatmap (NYU Depth V2)

<p align="center">
  <img src="docs/assets/rgb_to_depth_comparison.png" alt="NYU Depth V2 RGB to Depth and Error Heatmap" width="100%" />
</p>

### Outdoor Model Comparison (`depth-anything-v2-small` vs `midas-dpt-swinv2-tiny`)

<p align="center">
  <img src="docs/assets/outdoor_model_comparison.png" alt="Outdoor Model Comparison" width="100%" />
</p>

### 3D Point Cloud Reconstruction (NYU Depth V2 Metric + Kinect Intrinsics)

<p align="center">
  <img src="docs/assets/pointcloud_preview.png" alt="3D Point Cloud Preview" width="95%" />
</p>

### Depth-Based Image Effects

<p align="center">
  <img src="docs/assets/effects_showcase.png" alt="Depth-Based Effects Showcase" width="100%" />
</p>

---

## Camera Geometry & 3D Back-Projection

DepthCore implements a pinhole camera model in [geometry.py](src/depthcore/geometry.py) and [docs/CAMERA_GEOMETRY.md](docs/CAMERA_GEOMETRY.md):

$$
X = \frac{(u - c_x) Z}{f_x}, \qquad Y = \frac{(v - c_y) Z}{f_y}, \qquad Z = Z(u, v)
$$

- When calibrated `(fx, fy, cx, cy)` are provided, `CameraIntrinsics` records `is_approximate=False`.
- When intrinsics are unknown and `CameraIntrinsics.from_fov(...)` is used, `is_approximate=True` is propagated into `PointCloud` headers and metadata.
- Relative depth point clouds are explicitly flagged `is_metric=False` and must not be treated as metric 3D reconstructions without external scale calibration.

---

## Reproducible Benchmarks

All benchmarks below were executed on:
- **CPU**: Intel Core i7-12700H (14 physical / 20 logical cores)
- **RAM**: 16 GB (15.71 GB usable)
- **GPU**: NVIDIA GeForce RTX 3060 Laptop GPU (6 GB VRAM)
- **OS / Runtime**: Windows 11 x64, Python 3.12.9, PyTorch `2.14.1+cu126`

### 1. Synthetic Camera Geometry Validation (Independent of Neural Accuracy)

| Test Case | Passed | Max Error | Mean Error | Points |
|---|---|---:|---:|---:|
| `constant_depth_plane` (Z = 2.5 m) | Yes | 0.0 | 0.0 | 19,200 |
| `known_intrinsics_projection_roundtrip` | Yes | 1.42e-14 px | 6.39e-16 px | 200 |
| `depth_discontinuity_detection` | Yes | 0.0 | 0.0 | 240 edges |
| `invalid_depth_filtering` (NaN/Inf/<=0) | Yes | 0.0 | 0.0 | 8,000 |

### 2. Depth Accuracy on 25 Real NYU Depth V2 RGB-D Frames (0.1–10.0 m)

> Relative models are aligned to ground truth via explicit `least_squares_disparity` calibration before computing metric errors. Aligned results are **not** uncalibrated metric accuracy.

| Model & Mode | Alignment | AbsRel ↓ | SqRel ↓ | RMSE (m) ↓ | RMSE log ↓ | SI-Log ↓ | δ < 1.25 ↑ | Spearman ρ ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `depth-anything-v2-small` (raw) | `least_squares_disparity` | 0.0904 | 0.0603 | 0.4380 | 0.1434 | 14.240 | 0.9172 | 0.9091 |
| `depth-anything-v2-small` (edge-aware refined) | `least_squares_disparity` | 0.0901 | 0.0598 | 0.4364 | 0.1430 | 14.201 | 0.9175 | 0.9098 |
| `midas-dpt-swinv2-tiny` (raw, 256px) | `least_squares_disparity` | 0.0839 | 0.0539 | 0.4032 | 0.1212 | 12.055 | 0.9257 | 0.9060 |
| `depth-anything-v2-metric-indoor-small` (uncalibrated) | `none` | 0.2774 | 0.2919 | 0.8381 | 0.2760 | 16.285 | 0.4947 | 0.8782 |
| `depth-anything-v2-metric-indoor-small` (aligned) | `least_squares_scale_shift` | 0.0963 | 0.0603 | 0.3966 | 0.1418 | 14.115 | 0.8956 | 0.8782 |

### 3. CPU vs. CUDA Performance Benchmarks (`demo01.jpg`, 5 timed runs after warmup)

<p align="center">
  <img src="docs/assets/performance_chart.png" alt="CPU vs CUDA Performance Chart" width="95%" />
</p>

| Model | Device | Precision | Res | Load (ms) | P50 (ms) | P95 (ms) | IPS | Peak RAM (MB) | Peak VRAM (MB) | PointCloud (ms) | FP16 vs FP32 MAE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `depth-anything-v2-small` | `cpu` | `fp32` | 256 | 557.5 | 241.9 | 251.9 | 4.11 | 2053.8 | 0.0 | 54.7 | — |
| `depth-anything-v2-small` | `cpu` | `fp32` | 384 | 557.5 | 482.4 | 491.3 | 2.08 | 2142.9 | 0.0 | 49.6 | — |
| `depth-anything-v2-small` | `cpu` | `fp32` | 518 | 557.5 | 1004.2 | 1024.6 | 1.00 | 2255.0 | 0.0 | 53.7 | — |
| `depth-anything-v2-small` | `cuda:0` | `fp32` | 256 | 671.3 | 100.7 | 202.2 | 8.00 | 2250.7 | 152.8 | 51.3 | — |
| `depth-anything-v2-small` | `cuda:0` | `fp32` | 384 | 671.3 | 105.8 | 111.1 | 9.45 | 2251.3 | 210.6 | 53.1 | — |
| `depth-anything-v2-small` | `cuda:0` | `fp32` | 518 | 671.3 | 130.0 | 132.4 | 7.69 | 2252.7 | 302.9 | 49.7 | — |
| `depth-anything-v2-small` | `cuda:0` | `fp16` | 256 | 477.1 | 110.8 | 116.7 | 9.22 | 2364.5 | 159.6 | 52.9 | 0.000100 |
| `depth-anything-v2-small` | `cuda:0` | `fp16` | 384 | 477.1 | 109.5 | 112.1 | 9.22 | 2413.1 | 225.6 | 54.2 | 0.000083 |
| `depth-anything-v2-small` | `cuda:0` | `fp16` | 518 | 477.1 | 124.2 | 127.5 | 8.15 | 2429.8 | 331.9 | 56.8 | 0.000087 |
| `midas-dpt-swinv2-tiny` | `cpu` | `fp32` | 256 | 563.8 | 359.3 | 363.7 | 2.81 | 2322.2 | 0.0 | 50.1 | — |
| `midas-dpt-swinv2-tiny` | `cuda:0` | `fp32` | 256 | 717.6 | 121.3 | 128.2 | 8.50 | 2172.8 | 270.3 | 46.8 | — |
| `midas-dpt-swinv2-tiny` | `cuda:0` | `fp16` | 256 | 633.1 | 135.7 | 136.2 | 7.45 | 2205.5 | 240.6 | 49.3 | 0.000179 |

### 4. Real Video Temporal Consistency Evaluation (24 Frames each on CUDA, 384px)

| Video Clip | Resolution | Temporal Method | F2F Variation ↓ | Motion-Aligned Consistency ↓ | Flicker Index ↓ | Effective FPS |
|---|---|---|---:|---:|---:|---:|
| `ferris_wheel.mp4` | 1920x1080 | `none` (per-frame) | 0.044139 | 0.023062 | 0.005454 | 8.69 |
| `ferris_wheel.mp4` | 1920x1080 | `ema` (alpha=0.6) | 0.034406 | 0.017695 | 0.003425 | 7.56 |
| `ferris_wheel.mp4` | 1920x1080 | `scale_align` | 0.035507 | 0.018432 | 0.004677 | 5.18 |
| `ferris_wheel.mp4` | 1920x1080 | `optical_flow` | 0.039741 | **0.015000** | 0.003767 | 1.54 |
| `basketball.mp4` | 2160x4096 | `none` (per-frame) | 0.039220 | 0.028590 | 0.008432 | 3.16 |
| `basketball.mp4` | 2160x4096 | `ema` (alpha=0.6) | 0.027379 | 0.021944 | 0.004702 | 2.53 |
| `basketball.mp4` | 2160x4096 | `scale_align` | 0.027770 | 0.022154 | 0.005080 | 1.61 |
| `basketball.mp4` | 2160x4096 | `optical_flow` | 0.033359 | **0.021185** | 0.005200 | 0.41 |

---

## Known Limitations

- **Relative vs. Metric Scale**: `depth-anything-v2-small` and `midas-dpt-swinv2-tiny` predict affine-invariant inverse depth and cannot measure metric distance without external scale/shift calibration.
- **Domain Shift in Metric Checkpoints**: `depth-anything-v2-metric-indoor-small` was fine-tuned on synthetic Hypersim (0–20 m) and exhibits scale bias on real Kinect V1 NYU Depth V2 frames (`AbsRel=0.2774` unaligned vs. `0.0963` after least-squares scale/shift alignment).
- **Temporal Filtering Trade-Offs**: `ema`, `scale_align`, and `optical_flow` reduce frame-to-frame flicker but are post-hoc filters (not video-trained depth models) and can introduce motion lag or ghosting during fast occlusions; Farneback optical flow on 4K frames adds substantial CPU overhead (`2147 ms/frame` at 2160x4096).
- **Approximate Intrinsics**: Without camera calibration, `CameraIntrinsics.from_fov` assumes zero lens distortion and square pixels; 3D point clouds from approximate intrinsics are qualitative.
- **Single-View Threshold Masking**: `DepthEffects.threshold_mask` is geometric depth thresholding, not semantic instance/object segmentation.

---

## License

DepthCore source code is released under the [MIT License](LICENSE). Pretrained model checkpoints retain their respective upstream licenses (Apache-2.0 for `Depth-Anything-V2-Small-hf`, MIT for `Intel/dpt-swinv2-tiny-256`, and CC-BY-NC-4.0 for `Depth-Anything-V2-Metric-*-Small-hf`).
