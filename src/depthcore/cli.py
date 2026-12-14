"""Command-line interface for DepthCore."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from depthcore import __version__
from depthcore.benchmarks import (
    ReportGenerator,
    benchmark_estimator,
    run_synthetic_geometry_suite,
)
from depthcore.effects import DepthEffects
from depthcore.estimator import DepthEstimator
from depthcore.evaluation import DepthEvaluator
from depthcore.geometry import CameraIntrinsics
from depthcore.hardware import detect_hardware
from depthcore.io_image import SUPPORTED_IMAGE_EXTENSIONS, load_image
from depthcore.logging_utils import configure_logging
from depthcore.models import list_models
from depthcore.pointcloud import PointCloudGenerator
from depthcore.processing import DepthRefiner, RelativeDepthProcessor
from depthcore.video import TemporalDepthFilter, VideoDepthProcessor


def _load_depth_array(path: str | Path) -> np.ndarray:
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".npy":
        return np.load(p).astype(np.float32)
    if ext == ".npz":
        data = np.load(p)
        key = "depth" if "depth" in data else list(data.keys())[0]
        return data[key].astype(np.float32)
    if ext in (".png", ".tif", ".tiff"):
        with Image.open(p) as img:
            return np.asarray(img, dtype=np.float32)
    raise ValueError(f"Unsupported depth array file: {p}")


def _parse_intrinsics(args: argparse.Namespace, width: int, height: int) -> CameraIntrinsics:
    if args.fx is not None and args.fy is not None:
        cx = args.cx if args.cx is not None else width / 2.0
        cy = args.cy if args.cy is not None else height / 2.0
        return CameraIntrinsics(
            fx=float(args.fx),
            fy=float(args.fy),
            cx=float(cx),
            cy=float(cy),
            width=width,
            height=height,
            is_approximate=False,
            source="cli_calibrated",
        )
    return CameraIntrinsics.from_fov(width=width, height=height, fov_x_deg=float(args.fov))


def _cmd_inspect(args: argparse.Namespace) -> int:
    payload: dict[str, Any] = {
        "version": __version__,
        "hardware": detect_hardware().to_dict(),
        "models": [m.to_dict() for m in list_models()],
    }
    if args.input:
        p = Path(args.input)
        if p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
            loaded = load_image(p)
            payload["input"] = {
                "type": "image",
                "width": loaded.width,
                "height": loaded.height,
                "original_mode": loaded.original_mode,
                "exif_transposed": loaded.exif_transposed,
            }
        else:
            payload["input"] = {
                "type": "video",
                **VideoDepthProcessor.probe_video(p),
            }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_estimate(args: argparse.Namespace) -> int:
    est = DepthEstimator(
        model=args.model,
        device=args.device,
        precision=args.precision,
        resolution=args.resolution,
    )
    try:
        res = est.predict(args.image)
    finally:
        est.unload()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.image).stem
    depth_path = res.save_depth(out_dir / f"{stem}_depth.npy")
    vis_path = res.save_visualization(out_dir / f"{stem}_depth_{args.colormap}.png", colormap=args.colormap)

    summary = {
        "model_id": res.model_id,
        "device": res.device,
        "precision": res.precision,
        "unit": res.unit,
        "is_metric": res.is_metric,
        "direction_convention": res.direction_convention,
        "shape": list(res.shape),
        "inference_time_ms": res.inference_time_ms,
        "depth_path": str(depth_path),
        "visualization_path": str(vis_path),
    }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_refine(args: argparse.Namespace) -> int:
    depth = _load_depth_array(args.depth)
    guide = load_image(args.image).rgb if args.image else None
    refined = DepthRefiner.refine(
        depth,
        image=guide,
        method=args.method,
        strength=float(args.strength),
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, refined)
    if args.vis_output:
        vis = RelativeDepthProcessor.colorize(refined, colormap=args.colormap)
        Image.fromarray(vis, mode="RGB").save(args.vis_output)
    print(json.dumps({"refined_depth_path": str(out_path), "method": args.method, "strength": args.strength}, indent=2))
    return 0


def _cmd_pointcloud(args: argparse.Namespace) -> int:
    depth = _load_depth_array(args.depth)
    rgb = load_image(args.image).rgb if args.image else None
    h, w = depth.shape
    intrinsics = _parse_intrinsics(args, width=w, height=h)
    cloud = PointCloudGenerator.from_depth(
        depth=depth,
        image=rgb,
        intrinsics=intrinsics,
        is_metric=bool(args.metric),
        stride=int(args.stride),
        voxel_size=args.voxel_size,
        remove_outliers=bool(args.remove_outliers),
    )
    saved = cloud.save(args.output)
    print(
        json.dumps(
            {
                "output": str(saved),
                "num_points": cloud.num_points,
                "is_metric": cloud.is_metric,
                "is_approximate_intrinsics": cloud.is_approximate_intrinsics,
            },
            indent=2,
        )
    )
    return 0


def _cmd_video(args: argparse.Namespace) -> int:
    est = DepthEstimator(
        model=args.model,
        device=args.device,
        precision=args.precision,
        resolution=args.resolution,
    )
    tfilter = TemporalDepthFilter(
        method=args.temporal,
        alpha=float(args.alpha),
    )
    proc = VideoDepthProcessor(estimator=est, temporal_filter=tfilter)
    try:
        summary = proc.process(
            video_path=args.video,
            output_video_path=args.output_video,
            output_depth_dir=args.output_depth_dir,
            sample_stride=int(args.stride),
            max_frames=args.max_frames,
            colormap=args.colormap,
            side_by_side=not args.depth_only,
        )
    finally:
        est.unload()
    print(json.dumps(summary.to_dict(), indent=2))
    return 0


def _cmd_effects(args: argparse.Namespace) -> int:
    loaded = load_image(args.image)
    depth = _load_depth_array(args.depth)
    direction = args.direction

    if args.effect == "blur":
        out = DepthEffects.background_blur(
            loaded.rgb,
            depth,
            focal_depth=float(args.focal_depth),
            blur_strength=float(args.blur_strength),
            direction=direction,
        )
    elif args.effect == "foreground":
        out, _ = DepthEffects.foreground_separation(
            loaded.rgb,
            depth,
            threshold=float(args.threshold),
            direction=direction,
        )
    elif args.effect == "fog":
        out = DepthEffects.depth_fog(
            loaded.rgb,
            depth,
            density=float(args.density),
            direction=direction,
        )
    elif args.effect == "colormap":
        out = DepthEffects.color_map(depth, colormap=args.colormap)
    else:
        raise ValueError(f"Unsupported effect: {args.effect}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out, mode="RGB").save(out_path)
    print(json.dumps({"effect": args.effect, "output": str(out_path)}, indent=2))
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(
        p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )
    if not files:
        print(json.dumps({"processed": 0, "message": f"No supported images found in {in_dir}"}, indent=2))
        return 0

    est = DepthEstimator(
        model=args.model,
        device=args.device,
        precision=args.precision,
        resolution=args.resolution,
    )
    try:
        results = est.predict_batch(files, batch_size=int(args.batch_size))
    finally:
        est.unload()

    outputs = []
    for path, res in zip(files, results, strict=True):
        d_path = res.save_depth(out_dir / f"{path.stem}_depth.npy")
        v_path = res.save_visualization(out_dir / f"{path.stem}_vis.png", colormap=args.colormap)
        outputs.append(
            {
                "input": str(path),
                "depth_path": str(d_path),
                "vis_path": str(v_path),
                "inference_time_ms": res.inference_time_ms,
            }
        )
    print(json.dumps({"processed": len(outputs), "items": outputs}, indent=2))
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    pred = _load_depth_array(args.prediction)
    gt = _load_depth_array(args.ground_truth)
    metrics = DepthEvaluator.evaluate(
        prediction=pred,
        ground_truth=gt,
        min_depth=float(args.min_depth),
        max_depth=args.max_depth,
        prediction_is_inverse=bool(args.inverse),
        alignment=args.alignment,
    )
    print(json.dumps(metrics.to_dict(), indent=2))
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    geom = [c.to_dict() for c in run_synthetic_geometry_suite()]
    rows = benchmark_estimator(
        model=args.model,
        devices=args.devices,
        resolutions=args.resolutions,
        timed_runs=int(args.runs),
    )
    out_dir = Path(args.output_dir)
    ReportGenerator.save_benchmark_tables(
        rows,
        out_dir=out_dir,
        extra_summary={"synthetic_geometry": geom},
    )
    if rows:
        ReportGenerator.save_performance_chart(rows, out_dir / "performance_chart.png")
    print(
        json.dumps(
            {
                "synthetic_geometry": geom,
                "benchmarks": [r.to_dict() for r in rows],
                "output_dir": str(out_dir),
            },
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="depthcore",
        description="DepthCore: Monocular Depth Estimation, Camera Geometry & 3D Vision Toolkit",
    )
    parser.add_argument("--version", action="version", version=f"depthcore {__version__}")
    parser.add_argument("--log-level", default="WARNING", help="Logging level (DEBUG, INFO, WARNING, ERROR)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect hardware, models, or an input image/video")
    p_ins.add_argument("--input", help="Optional path to an image or video file")
    p_ins.set_defaults(func=_cmd_inspect)

    p_est = sub.add_parser("estimate", help="Estimate depth map for a single RGB image")
    p_est.add_argument("image", help="Path to input RGB image")
    p_est.add_argument("--model", default="depth-anything-v2-small")
    p_est.add_argument("--device", default="auto")
    p_est.add_argument("--precision", default="auto")
    p_est.add_argument("--resolution", type=int, default=None)
    p_est.add_argument("--colormap", default="inferno")
    p_est.add_argument("--output-dir", default="outputs")
    p_est.set_defaults(func=_cmd_estimate)

    p_ref = sub.add_parser("refine", help="Refine a saved depth map (.npy/.npz)")
    p_ref.add_argument("depth", help="Path to saved depth map")
    p_ref.add_argument("--image", help="Optional guide RGB image for edge-aware filtering")
    p_ref.add_argument("--method", default="edge_aware", choices=["median", "bilateral", "edge_aware"])
    p_ref.add_argument("--strength", type=float, default=0.5)
    p_ref.add_argument("--colormap", default="inferno")
    p_ref.add_argument("--output", default="outputs/refined_depth.npy")
    p_ref.add_argument("--vis-output", default=None)
    p_ref.set_defaults(func=_cmd_refine)

    p_pc = sub.add_parser("pointcloud", help="Back-project depth map (+ optional RGB) into 3D point cloud")
    p_pc.add_argument("depth", help="Path to depth map (.npy/.npz)")
    p_pc.add_argument("--image", help="Optional RGB image for vertex colors")
    p_pc.add_argument("--fx", type=float, default=None)
    p_pc.add_argument("--fy", type=float, default=None)
    p_pc.add_argument("--cx", type=float, default=None)
    p_pc.add_argument("--cy", type=float, default=None)
    p_pc.add_argument("--fov", type=float, default=60.0, help="Approximate FOV (deg) if fx/fy omitted")
    p_pc.add_argument("--metric", action="store_true", help="Mark depth as metric meters")
    p_pc.add_argument("--stride", type=int, default=2)
    p_pc.add_argument("--voxel-size", type=float, default=None)
    p_pc.add_argument("--remove-outliers", action="store_true")
    p_pc.add_argument("--output", default="outputs/scene.ply")
    p_pc.set_defaults(func=_cmd_pointcloud)

    p_vid = sub.add_parser("video", help="Stream-process video depth with temporal consistency")
    p_vid.add_argument("video", help="Input video file (.mp4/.mov/.avi/.mkv)")
    p_vid.add_argument("--model", default="depth-anything-v2-small")
    p_vid.add_argument("--device", default="auto")
    p_vid.add_argument("--precision", default="auto")
    p_vid.add_argument("--resolution", type=int, default=384)
    p_vid.add_argument("--temporal", default="scale_align", choices=["none", "ema", "scale_align", "optical_flow"])
    p_vid.add_argument("--alpha", type=float, default=0.6)
    p_vid.add_argument("--stride", type=int, default=1)
    p_vid.add_argument("--max-frames", type=int, default=None)
    p_vid.add_argument("--colormap", default="inferno")
    p_vid.add_argument("--depth-only", action="store_true")
    p_vid.add_argument("--output-video", default="outputs/depth_video.mp4")
    p_vid.add_argument("--output-depth-dir", default=None)
    p_vid.set_defaults(func=_cmd_video)

    p_eff = sub.add_parser("effects", help="Apply depth-based visual effects to an image")
    p_eff.add_argument("image", help="Input RGB image")
    p_eff.add_argument("depth", help="Depth map (.npy/.npz)")
    p_eff.add_argument("--effect", default="blur", choices=["blur", "foreground", "fog", "colormap"])
    p_eff.add_argument("--direction", default="higher_is_closer", choices=["higher_is_closer", "higher_is_farther"])
    p_eff.add_argument("--focal-depth", type=float, default=0.25)
    p_eff.add_argument("--blur-strength", type=float, default=21.0)
    p_eff.add_argument("--threshold", type=float, default=0.45)
    p_eff.add_argument("--density", type=float, default=0.75)
    p_eff.add_argument("--colormap", default="inferno")
    p_eff.add_argument("--output", default="outputs/effect.png")
    p_eff.set_defaults(func=_cmd_effects)

    p_bat = sub.add_parser("batch", help="Batch-process a directory of images")
    p_bat.add_argument("input_dir")
    p_bat.add_argument("--output-dir", default="outputs/batch")
    p_bat.add_argument("--model", default="depth-anything-v2-small")
    p_bat.add_argument("--device", default="auto")
    p_bat.add_argument("--precision", default="auto")
    p_bat.add_argument("--resolution", type=int, default=None)
    p_bat.add_argument("--batch-size", type=int, default=2)
    p_bat.add_argument("--colormap", default="inferno")
    p_bat.set_defaults(func=_cmd_batch)

    p_eval = sub.add_parser("evaluate", help="Evaluate a predicted depth map against ground-truth depth")
    p_eval.add_argument("prediction")
    p_eval.add_argument("ground_truth")
    p_eval.add_argument("--inverse", action="store_true", help="Prediction is inverse depth (disparity)")
    p_eval.add_argument(
        "--alignment",
        default="least_squares_scale_shift",
        choices=["none", "median_scale", "least_squares_scale_shift", "least_squares_disparity"],
    )
    p_eval.add_argument("--min-depth", type=float, default=1e-3)
    p_eval.add_argument("--max-depth", type=float, default=None)
    p_eval.set_defaults(func=_cmd_evaluate)

    p_bench = sub.add_parser("benchmark", help="Run synthetic geometry and CPU/CUDA performance benchmarks")
    p_bench.add_argument("--model", default="depth-anything-v2-small")
    p_bench.add_argument("--devices", nargs="+", default=["cpu", "cuda"])
    p_bench.add_argument("--resolutions", nargs="+", type=int, default=[256, 384, 518])
    p_bench.add_argument("--runs", type=int, default=5)
    p_bench.add_argument("--output-dir", default="benchmarks/results")
    p_bench.set_defaults(func=_cmd_benchmark)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
