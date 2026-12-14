"""Reproducible end-to-end DepthCore benchmark, evaluation, and visual report script."""

from __future__ import annotations

import io
import json
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import av
import h5py
import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from depthcore import (  # noqa: E402
    CameraIntrinsics,
    DepthEstimator,
    DepthEvaluator,
    DepthRefiner,
    PointCloudGenerator,
    TemporalDepthFilter,
    VideoDepthProcessor,
    detect_hardware,
)
from depthcore.benchmarks import (  # noqa: E402
    BenchmarkRow,
    ReportGenerator,
    benchmark_estimator,
    run_synthetic_geometry_suite,
)
from depthcore.processing import RelativeDepthProcessor  # noqa: E402

CACHE_DIR = Path("benchmarks/cache")
NYU_DIR = CACHE_DIR / "nyu_subset"
MEDIA_DIR = CACHE_DIR / "media"
RESULTS_DIR = Path("benchmarks/results")
ASSETS_DIR = Path("docs/assets")

NYU_VAL_TAR_URL = (
    "https://huggingface.co/datasets/sayakpaul/nyu_depth_v2/resolve/main/data/val-000000.tar"
)
MEDIA_URLS = {
    "demo01.jpg": "https://raw.githubusercontent.com/DepthAnything/Depth-Anything-V2/main/assets/examples/demo01.jpg",
    "demo02.jpg": "https://raw.githubusercontent.com/DepthAnything/Depth-Anything-V2/main/assets/examples/demo02.jpg",
    "ferris_wheel.mp4": "https://raw.githubusercontent.com/DepthAnything/Depth-Anything-V2/main/assets/examples_video/ferris_wheel.mp4",
    "basketball.mp4": "https://raw.githubusercontent.com/DepthAnything/Depth-Anything-V2/main/assets/examples_video/basketball.mp4",
}


def fetch_nyu_subset(count: int = 25) -> list[tuple[Path, Path]]:
    """Stream up to `count` NYU Depth V2 RGB+GT-depth .h5 entries without downloading the full tar."""
    NYU_DIR.mkdir(parents=True, exist_ok=True)
    existing = sorted(NYU_DIR.glob("nyu_*_rgb.png"))
    if len(existing) >= count:
        pairs = []
        for rgb_p in existing[:count]:
            stem = rgb_p.name.replace("_rgb.png", "")
            pairs.append((rgb_p, NYU_DIR / f"{stem}_depth.npy"))
        return pairs

    print(f"Streaming {count} NYU Depth V2 RGB-D frames from HuggingFace...")
    req = urllib.request.Request(NYU_VAL_TAR_URL, headers={"User-Agent": "DepthCore-Benchmark/1.0"})
    pairs: list[tuple[Path, Path]] = []
    with urllib.request.urlopen(req, timeout=60) as resp, tarfile.open(fileobj=resp, mode="r|") as tar:
        idx = 0
        for member in tar:
            if not member.isfile() or not member.name.endswith(".h5"):
                continue
            f_obj = tar.extractfile(member)
            if f_obj is None:
                continue
            raw_bytes = f_obj.read()
            with h5py.File(io.BytesIO(raw_bytes), "r") as h5f:
                rgb = np.transpose(np.array(h5f["rgb"]), (1, 2, 0)).astype(np.uint8)
                depth = np.array(h5f["depth"], dtype=np.float32)

            rgb_path = NYU_DIR / f"nyu_{idx:03d}_rgb.png"
            depth_path = NYU_DIR / f"nyu_{idx:03d}_depth.npy"
            Image.fromarray(rgb, mode="RGB").save(rgb_path)
            np.save(depth_path, depth)
            pairs.append((rgb_path, depth_path))
            idx += 1
            if idx >= count:
                break
    print(f"Cached {len(pairs)} NYU Depth V2 pairs in {NYU_DIR}.")
    return pairs


def fetch_media() -> dict[str, Path]:
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    for name, url in MEDIA_URLS.items():
        dest = MEDIA_DIR / name
        if not dest.exists():
            print(f"Downloading {name}...")
            urllib.request.urlretrieve(url, dest)
        out[name] = dest
    return out


def aggregate_metrics(items: list[dict[str, Any]]) -> dict[str, Any]:
    keys = ["abs_rel", "sq_rel", "rmse", "rmse_log", "silog", "delta1", "delta2", "delta3", "spearman_rho"]
    agg = {k: round(float(np.mean([x[k] for x in items])), 4) for k in keys}
    agg["num_images"] = len(items)
    agg["alignment_method"] = items[0]["alignment_method"]
    return agg


def evaluate_models_on_nyu(pairs: list[tuple[Path, Path]]) -> dict[str, Any]:
    print(f"Evaluating neural models on {len(pairs)} NYU Depth V2 images...")
    results: dict[str, Any] = {}

    # 1. Depth Anything V2 Small (Relative inverse depth) + refinement comparison
    est_dav2 = DepthEstimator(model="depth-anything-v2-small", device="auto")
    raw_metrics: list[dict[str, Any]] = []
    ref_metrics: list[dict[str, Any]] = []
    sample0_dav2 = None
    sample0_gt = None
    sample0_refined = None
    sample0_aligned = None

    try:
        for i, (rgb_p, gt_p) in enumerate(pairs):
            gt = np.load(gt_p)
            res = est_dav2.predict(rgb_p)
            m_raw = DepthEvaluator.evaluate(
                res.depth,
                gt,
                min_depth=0.1,
                max_depth=10.0,
                prediction_is_inverse=True,
                alignment="least_squares_disparity",
            )
            raw_metrics.append(m_raw.to_dict())

            refined = DepthRefiner.refine(res.depth, image=res.image, method="edge_aware", strength=0.4)
            m_ref = DepthEvaluator.evaluate(
                refined,
                gt,
                min_depth=0.1,
                max_depth=10.0,
                prediction_is_inverse=True,
                alignment="least_squares_disparity",
            )
            ref_metrics.append(m_ref.to_dict())

            if i == 0:
                sample0_dav2 = res
                sample0_gt = gt
                sample0_refined = refined
                inv_gt = 1.0 / np.maximum(gt, 0.1)
                valid = np.isfinite(gt) & (gt >= 0.1) & (gt <= 10.0)
                aligned_inv, _, _ = RelativeDepthProcessor.align_scale_and_shift(
                    res.depth, inv_gt, valid_mask=valid, method="least_squares"
                )
                sample0_aligned = 1.0 / np.maximum(aligned_inv, 1e-4)
    finally:
        est_dav2.unload()

    results["depth-anything-v2-small (raw, aligned)"] = aggregate_metrics(raw_metrics)
    results["depth-anything-v2-small (edge_aware refined, aligned)"] = aggregate_metrics(ref_metrics)

    # Save RGB -> Depth + GT error panel
    if sample0_dav2 is not None and sample0_refined is not None:
        ReportGenerator.save_depth_panel(
            result=sample0_dav2,
            refined_depth=sample0_refined,
            out_path=ASSETS_DIR / "rgb_to_depth_comparison.png",
            ground_truth=sample0_gt,
            aligned_pred=sample0_aligned,
        )

    # 2. MiDaS DPT SwinV2-Tiny (Relative inverse depth, MIT)
    est_midas = DepthEstimator(model="midas-dpt-swinv2-tiny", device="auto")
    midas_metrics: list[dict[str, Any]] = []
    try:
        for rgb_p, gt_p in pairs:
            gt = np.load(gt_p)
            res = est_midas.predict(rgb_p)
            m = DepthEvaluator.evaluate(
                res.depth,
                gt,
                min_depth=0.1,
                max_depth=10.0,
                prediction_is_inverse=True,
                alignment="least_squares_disparity",
            )
            midas_metrics.append(m.to_dict())
    finally:
        est_midas.unload()

    results["midas-dpt-swinv2-tiny (raw, aligned)"] = aggregate_metrics(midas_metrics)

    # 3. Depth Anything V2 Metric Indoor Small (uncalibrated metric meters + scale-aligned check)
    est_metric = DepthEstimator(model="depth-anything-v2-metric-indoor-small", device="auto")
    metric_unaligned: list[dict[str, Any]] = []
    metric_aligned: list[dict[str, Any]] = []
    try:
        for i, (rgb_p, gt_p) in enumerate(pairs):
            gt = np.load(gt_p)
            res = est_metric.predict(rgb_p)
            m_none = DepthEvaluator.evaluate(
                res.depth,
                gt,
                min_depth=0.1,
                max_depth=10.0,
                prediction_is_inverse=False,
                alignment="none",
            )
            metric_unaligned.append(m_none.to_dict())

            m_ls = DepthEvaluator.evaluate(
                res.depth,
                gt,
                min_depth=0.1,
                max_depth=10.0,
                prediction_is_inverse=False,
                alignment="least_squares_scale_shift",
            )
            metric_aligned.append(m_ls.to_dict())

            if i == 0:
                # Generate real 3D point cloud from metric indoor prediction using NYU Kinect intrinsics
                h, w = res.shape
                kinect = CameraIntrinsics(
                    fx=518.86 * (w / 640.0),
                    fy=519.47 * (h / 480.0),
                    cx=325.58 * (w / 640.0),
                    cy=253.74 * (h / 480.0),
                    width=w,
                    height=h,
                    is_approximate=False,
                    source="nyu_kinect_v1",
                )
                cloud = PointCloudGenerator.from_depth(
                    depth=res.depth,
                    image=res.image,
                    intrinsics=kinect,
                    is_metric=True,
                    depth_min=0.2,
                    depth_max=10.0,
                    stride=2,
                    voxel_size=0.03,
                )
                ReportGenerator.save_pointcloud_preview(cloud, ASSETS_DIR / "pointcloud_preview.png")
                cloud.save(RESULTS_DIR / "nyu_sample_000_metric.ply")
    finally:
        est_metric.unload()

    results["depth-anything-v2-metric-indoor-small (unaligned metric)"] = aggregate_metrics(metric_unaligned)
    results["depth-anything-v2-metric-indoor-small (scale_shift aligned)"] = aggregate_metrics(metric_aligned)
    return results


def generate_outdoor_visuals(media: dict[str, Path]) -> None:
    demo1 = media["demo01.jpg"]
    est1 = DepthEstimator(model="depth-anything-v2-small", device="auto")
    try:
        res1 = est1.predict(demo1)
    finally:
        est1.unload()

    est2 = DepthEstimator(model="midas-dpt-swinv2-tiny", device="auto")
    try:
        res2 = est2.predict(demo1)
    finally:
        est2.unload()

    # Effects showcase
    ReportGenerator.save_effects_panel(
        res1.image,
        res1.depth,
        ASSETS_DIR / "effects_showcase.png",
        direction=res1.direction_convention,
    )

    # Two-model comparison on outdoor photo
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=150)
    axes[0].imshow(res1.image)
    axes[0].set_title("Outdoor RGB (demo01)")
    axes[1].imshow(RelativeDepthProcessor.colorize(res1.depth, colormap="inferno"))
    axes[1].set_title(f"Depth Anything V2 Small\n({res1.inference_time_ms:.1f} ms on {res1.device})")
    axes[2].imshow(RelativeDepthProcessor.colorize(res2.depth, colormap="inferno"))
    axes[2].set_title(f"MiDaS DPT SwinV2-Tiny\n({res2.inference_time_ms:.1f} ms on {res2.device})")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "outdoor_model_comparison.png", bbox_inches="tight")
    plt.close(fig)


def evaluate_real_videos(media: dict[str, Path]) -> dict[str, Any]:
    print("Evaluating real video depth & temporal consistency...")
    vid_reports: dict[str, Any] = {}
    est = DepthEstimator(model="depth-anything-v2-small", device="auto", resolution=384)
    try:
        for vid_key in ("ferris_wheel.mp4", "basketball.mp4"):
            vid_path = media[vid_key]
            # Decode first 24 frames into a bounded local list only for comparative multi-method evaluation
            frames: list[np.ndarray] = []
            with av.open(str(vid_path)) as container:
                stream = container.streams.video[0]
                for frame in container.decode(stream):
                    frames.append(frame.to_ndarray(format="rgb24"))
                    if len(frames) >= 24:
                        break

            # Run raw per-frame predictions once to measure temporal filter comparison fairly
            raw_depths: list[np.ndarray] = []
            t0 = time.perf_counter()
            for fr in frames:
                raw_depths.append(est.predict(fr, resolution=384).depth)
            infer_s = time.perf_counter() - t0

            method_stats: dict[str, Any] = {}
            for method in ("none", "ema", "scale_align", "optical_flow"):
                tf = TemporalDepthFilter(method=method, alpha=0.6)
                filtered_seq: list[np.ndarray] = []
                tf_t0 = time.perf_counter()
                for fr, d in zip(frames, raw_depths, strict=True):
                    fd, _ = tf.apply(fr, d)
                    filtered_seq.append(fd)
                filter_s = time.perf_counter() - tf_t0
                tm = DepthEvaluator.evaluate_temporal_sequence(filtered_seq, frames_rgb=frames)
                total_s = infer_s + filter_s
                method_stats[method] = {
                    **tm.to_dict(),
                    "effective_fps": round(len(frames) / max(total_s, 1e-6), 2),
                    "filter_overhead_ms_per_frame": round((filter_s / len(frames)) * 1000.0, 3),
                }

            # Also run full streaming VideoDepthProcessor end-to-end on the clip
            proc = VideoDepthProcessor(estimator=est, temporal_filter=TemporalDepthFilter(method="scale_align"))
            stream_summary = proc.process(
                video_path=vid_path,
                output_video_path=CACHE_DIR / f"{vid_path.stem}_depth_preview.mp4",
                max_frames=24,
                resolution=384,
            )
            vid_reports[vid_key] = {
                "frames_tested": len(frames),
                "resolution_hw": [int(frames[0].shape[0]), int(frames[0].shape[1])],
                "streaming_summary": stream_summary.to_dict(),
                "temporal_comparison": method_stats,
            }
    finally:
        est.unload()
    return vid_reports


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    hw = detect_hardware().to_dict()
    geom = [c.to_dict() for c in run_synthetic_geometry_suite()]
    nyu_pairs = fetch_nyu_subset(count=25)
    media = fetch_media()

    accuracy_results = evaluate_models_on_nyu(nyu_pairs)
    generate_outdoor_visuals(media)
    video_results = evaluate_real_videos(media)

    sample_rgb = np.asarray(Image.open(media["demo01.jpg"]).convert("RGB"))
    perf_dav2: list[BenchmarkRow] = benchmark_estimator(
        model="depth-anything-v2-small",
        devices=("cpu", "cuda"),
        resolutions=(256, 384, 518),
        image=sample_rgb,
        warmup_runs=1,
        timed_runs=5,
        include_fp16_quality_check=True,
    )
    perf_midas: list[BenchmarkRow] = benchmark_estimator(
        model="midas-dpt-swinv2-tiny",
        devices=("cpu", "cuda"),
        resolutions=(256,),
        image=sample_rgb,
        warmup_runs=1,
        timed_runs=5,
        include_fp16_quality_check=True,
    )
    all_rows = perf_dav2 + perf_midas
    ReportGenerator.save_performance_chart(perf_dav2, ASSETS_DIR / "performance_chart.png")
    ReportGenerator.save_benchmark_tables(
        all_rows,
        out_dir=RESULTS_DIR,
        extra_summary={
            "synthetic_geometry": geom,
            "nyu_depth_v2_accuracy": accuracy_results,
            "video_temporal_evaluation": video_results,
        },
    )
    full_path = RESULTS_DIR / "full_benchmark_summary.json"
    full_path.write_text(
        json.dumps(
            {
                "hardware": hw,
                "synthetic_geometry": geom,
                "nyu_depth_v2_accuracy": accuracy_results,
                "video_temporal_evaluation": video_results,
                "performance_benchmarks": [r.to_dict() for r in all_rows],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"All benchmarks complete! Summary written to {full_path}")


if __name__ == "__main__":
    main()
