# Changelog

All notable changes to **DepthCore** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-14

### Added
- **Model Registry & Management**: Integrated `depth-anything-v2-small` (`depth-anything/Depth-Anything-V2-Small-hf`, Apache-2.0, relative inverse depth), `midas-dpt-swinv2-tiny` (`Intel/dpt-swinv2-tiny-256`, MIT, relative inverse depth), `depth-anything-v2-metric-indoor-small` (Hypersim metric meters), and `depth-anything-v2-metric-outdoor-small` (Virtual KITTI 2 metric meters) with strict safetensors-first loading and `trust_remote_code=False`.
- **Image Input Engine**: Safe loading for PNG, JPEG, WEBP, BMP, TIFF, NumPy arrays, and PIL images with EXIF orientation correction, aspect-ratio-preserving resizing, configurable file-size and dimension limits.
- **Depth Estimation Engine**: `DepthEstimator` and `DepthResult` with single-image and batch inference, CPU/CUDA auto-selection, mixed precision (`fp16`/`bf16`), and controlled OOM fallback.
- **Relative & Metric Depth Processing**: Percentile normalization, inverse-depth conversion, invalid-value masking, scale/shift alignment, and explicit separation of relative vs metric depth units.
- **Depth Map Refinement**: `DepthRefiner` with median filtering, bilateral filtering, RGB-guided joint bilateral filtering, invalid depth interpolation, and discontinuity detection.
- **Camera Geometry Engine**: `CameraIntrinsics` pinhole camera model with intrinsic matrix handling, resolution scaling, 3D projection, and 2D-to-3D back-projection.
- **3D Point Cloud Generation**: `PointCloudGenerator` and `PointCloud` supporting XYZ and RGB point clouds, stride/max-point sampling, voxel downsampling, statistical outlier removal, and PLY/XYZ/NPZ export.
- **Depth-Based Image Effects**: `DepthEffects` supporting depth-aware background blur, depth threshold masking, foreground/background separation, atmospheric depth fog, and color mapping.
- **Video Depth & Temporal Consistency**: Streaming `VideoDepthProcessor` using PyAV with bounded buffering, cancellation, progress reporting, and `TemporalDepthFilter` (EMA, robust scale alignment, optical-flow-assisted alignment, scene-change reset).
- **Evaluation & Benchmarking**: `DepthEvaluator` (AbsRel, SqRel, RMSE, RMSE log, SI-Log, delta thresholds, Spearman rank correlation, temporal flicker/consistency), synthetic geometry tests, hardware benchmarks, and PNG/CSV/JSON/Markdown report generation.
- **CLI & Python SDK**: Full `depthcore` CLI (`inspect`, `estimate`, `refine`, `pointcloud`, `video`, `effects`, `batch`, `evaluate`, `benchmark`, `--version`).
