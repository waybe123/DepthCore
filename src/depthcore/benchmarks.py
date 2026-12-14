"""Synthetic camera geometry validation, hardware benchmarks, and report generation."""

from __future__ import annotations

import csv
import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from depthcore.effects import DepthEffects  # noqa: E402
from depthcore.estimator import DepthEstimator, DepthResult  # noqa: E402
from depthcore.geometry import CameraIntrinsics  # noqa: E402
from depthcore.hardware import MemoryTracker, detect_hardware  # noqa: E402
from depthcore.pointcloud import PointCloud, PointCloudGenerator  # noqa: E402
from depthcore.processing import DepthRefiner, RelativeDepthProcessor  # noqa: E402


@dataclass(frozen=True)
class SyntheticGeometryCase:
    """Result for one controlled synthetic camera geometry test case."""

    name: str
    passed: bool
    max_error: float
    mean_error: float
    point_count: int
    notes: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_synthetic_geometry_suite() -> list[SyntheticGeometryCase]:
    """Run controlled synthetic geometry tests (kept strictly separate from neural accuracy)."""
    cases: list[SyntheticGeometryCase] = []
    width, height = 160, 120
    intrinsics = CameraIntrinsics(
        fx=200.0, fy=200.0, cx=80.0, cy=60.0, width=width, height=height, is_approximate=False
    )

    # 1. Constant depth plane: Z = 2.5 m everywhere
    plane_z = np.full((height, width), 2.5, dtype=np.float32)
    cloud_plane = PointCloudGenerator.from_depth(plane_z, intrinsics=intrinsics, is_metric=True)
    z_err = np.abs(cloud_plane.points[:, 2] - 2.5)
    cases.append(
        SyntheticGeometryCase(
            name="constant_depth_plane",
            passed=bool(np.max(z_err) < 1e-5 and cloud_plane.num_points == width * height),
            max_error=float(np.max(z_err)),
            mean_error=float(np.mean(z_err)),
            point_count=cloud_plane.num_points,
            notes="Constant Z=2.5m plane back-projection error.",
        )
    )

    # 2. Known 3D coordinates round-trip project -> back-project
    rng = np.random.default_rng(42)
    pts_gt = np.column_stack(
        [
            rng.uniform(-1.0, 1.0, size=200),
            rng.uniform(-0.8, 0.8, size=200),
            rng.uniform(1.0, 8.0, size=200),
        ]
    )
    uv, z_vals = intrinsics.project(pts_gt)
    # Build sparse depth at exact integer pixels for round-trip test
    u_int = np.clip(np.round(uv[:, 0]).astype(int), 0, width - 1)
    v_int = np.clip(np.round(uv[:, 1]).astype(int), 0, height - 1)
    exact_pts = np.column_stack(
        [
            (u_int - intrinsics.cx) * z_vals / intrinsics.fx,
            (v_int - intrinsics.cy) * z_vals / intrinsics.fy,
            z_vals,
        ]
    )
    uv_round, z_round = intrinsics.project(exact_pts)
    pix_err = np.linalg.norm(uv_round - np.column_stack([u_int, v_int]), axis=1)
    cases.append(
        SyntheticGeometryCase(
            name="known_intrinsics_projection_roundtrip",
            passed=bool(np.max(pix_err) < 1e-6 and np.max(np.abs(z_round - z_vals)) < 1e-6),
            max_error=float(np.max(pix_err)),
            mean_error=float(np.mean(pix_err)),
            point_count=len(exact_pts),
            notes="Exact pinhole projection and back-projection consistency.",
        )
    )

    # 3. Depth discontinuities (step edge from 1.5 m to 6.0 m)
    step_depth = np.full((height, width), 6.0, dtype=np.float32)
    step_depth[:, : width // 2] = 1.5
    disc = DepthRefiner.detect_discontinuities(step_depth, gradient_threshold=0.5)
    seam_detected = bool(np.all(disc.edge_mask[:, width // 2 - 1 : width // 2 + 1]))
    flat_clean = bool(not np.any(disc.edge_mask[:, : width // 2 - 2]))
    cases.append(
        SyntheticGeometryCase(
            name="depth_discontinuity_detection",
            passed=seam_detected and flat_clean,
            max_error=0.0 if (seam_detected and flat_clean) else 1.0,
            mean_error=0.0 if (seam_detected and flat_clean) else 1.0,
            point_count=int(np.sum(disc.edge_mask)),
            notes="Step-edge discontinuity detection at x=W/2.",
        )
    )

    # 4. Invalid depth regions (NaN, Inf, <= 0)
    invalid_depth = np.full((height, width), 3.0, dtype=np.float32)
    invalid_depth[:20, :] = np.nan
    invalid_depth[20:40, :] = np.inf
    invalid_depth[40:60, :] = -1.0
    invalid_depth[60:70, :] = 0.0
    cloud_inv = PointCloudGenerator.from_depth(invalid_depth, intrinsics=intrinsics, is_metric=True)
    expected_valid = (height - 70) * width
    cases.append(
        SyntheticGeometryCase(
            name="invalid_depth_filtering",
            passed=bool(cloud_inv.num_points == expected_valid),
            max_error=float(abs(cloud_inv.num_points - expected_valid)),
            mean_error=float(abs(cloud_inv.num_points - expected_valid)),
            point_count=cloud_inv.num_points,
            notes="Filters NaN, Inf, zero, and negative depths prior to 3D reconstruction.",
        )
    )

    return cases


@dataclass(frozen=True)
class BenchmarkRow:
    """Single hardware/resolution benchmark measurement row."""

    model_id: str
    device: str
    precision: str
    resolution: int
    load_time_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    images_per_sec: float
    peak_ram_mb: float
    peak_vram_mb: float
    model_size_mb: float
    pointcloud_ms: float
    fp16_mae_vs_fp32: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def benchmark_estimator(
    model: str = "depth-anything-v2-small",
    devices: Sequence[str] = ("cpu", "cuda"),
    resolutions: Sequence[int] = (256, 384, 518),
    image: np.ndarray | None = None,
    warmup_runs: int = 1,
    timed_runs: int = 5,
    include_fp16_quality_check: bool = True,
) -> list[BenchmarkRow]:
    """Run reproducible latency, throughput, RAM/VRAM, and pointcloud benchmarks."""
    if image is None:
        rng = np.random.default_rng(0)
        test_img = rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
    else:
        test_img = image

    hw = detect_hardware()
    rows: list[BenchmarkRow] = []

    for dev in devices:
        if dev.startswith("cuda") and not hw.cuda_available:
            continue

        precisions = ["fp32"]
        if dev.startswith("cuda") and hw.fp16_supported:
            precisions.append("fp16")

        for prec in precisions:
            est = DepthEstimator(model=model, device=dev, precision=prec, auto_load=True)
            try:
                for res in resolutions:
                    if "swinv2" in est.spec.architecture.lower() and res != 256:
                        continue

                    for _ in range(warmup_runs):
                        est.predict(test_img, resolution=res)

                    latencies: list[float] = []
                    peak_ram = 0.0
                    peak_vram = 0.0
                    last_res: DepthResult | None = None

                    for _ in range(timed_runs):
                        with MemoryTracker(est.device) as tr:
                            last_res = est.predict(test_img, resolution=res)
                        latencies.append(tr.elapsed_ms)
                        peak_ram = max(peak_ram, tr.peak_ram_mb)
                        peak_vram = max(peak_vram, tr.peak_vram_mb)

                    p50 = float(np.percentile(latencies, 50))
                    p95 = float(np.percentile(latencies, 95))
                    ips = 1000.0 / max(float(np.mean(latencies)), 1e-6)

                    pc_t0 = time.perf_counter()
                    if last_res is not None:
                        _ = PointCloudGenerator.from_depth(
                            depth=last_res.depth,
                            image=last_res.image,
                            is_metric=last_res.is_metric,
                            stride=2,
                        )
                    pc_ms = (time.perf_counter() - pc_t0) * 1000.0

                    mae_diff: float | None = None
                    if include_fp16_quality_check and prec == "fp16" and last_res is not None:
                        est_fp32 = DepthEstimator(
                            model=model, device=dev, precision="fp32", local_files_only=True, auto_load=True
                        )
                        try:
                            ref_res = est_fp32.predict(test_img, resolution=res)
                            mae_diff = round(
                                float(np.mean(np.abs(last_res.normalized_depth - ref_res.normalized_depth))),
                                6,
                            )
                        finally:
                            est_fp32.unload()

                    rows.append(
                        BenchmarkRow(
                            model_id=est.spec.model_id,
                            device=str(est.device),
                            precision=prec,
                            resolution=res,
                            load_time_ms=round(est.load_time_ms, 2),
                            p50_latency_ms=round(p50, 2),
                            p95_latency_ms=round(p95, 2),
                            images_per_sec=round(ips, 2),
                            peak_ram_mb=round(peak_ram, 2),
                            peak_vram_mb=round(peak_vram, 2),
                            model_size_mb=est.spec.model_size_mb,
                            pointcloud_ms=round(pc_ms, 2),
                            fp16_mae_vs_fp32=mae_diff,
                        )
                    )
            finally:
                est.unload()

    return rows


class ReportGenerator:
    """Generate static PNG comparison figures and CSV/JSON/Markdown benchmark reports."""

    @staticmethod
    def save_depth_panel(
        result: DepthResult,
        refined_depth: np.ndarray,
        out_path: str | Path,
        ground_truth: np.ndarray | None = None,
        aligned_pred: np.ndarray | None = None,
    ) -> Path:
        """Render a multi-panel PNG comparing RGB, raw/colorized/refined depth, and optional GT error."""
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        has_gt = ground_truth is not None and aligned_pred is not None
        cols = 5 if has_gt else 4
        fig, axes = plt.subplots(1, cols, figsize=(4.2 * cols, 4.0), dpi=150)

        axes[0].imshow(result.image)
        axes[0].set_title("Original RGB")

        axes[1].imshow(result.normalized_depth, cmap="gray")
        axes[1].set_title("Raw Depth (Norm)")

        color_vis = RelativeDepthProcessor.colorize(result.depth, colormap="inferno")
        axes[2].imshow(color_vis)
        axes[2].set_title(f"{result.model_id}\n({result.unit})")

        ref_vis = RelativeDepthProcessor.colorize(refined_depth, colormap="inferno")
        axes[3].imshow(ref_vis)
        axes[3].set_title("Refined (Edge-Aware)")

        if has_gt and ground_truth is not None and aligned_pred is not None:
            valid = np.isfinite(ground_truth) & (ground_truth > 0)
            err = np.where(valid, np.abs(aligned_pred - ground_truth), 0.0)
            im = axes[4].imshow(err, cmap="hot", vmin=0.0, vmax=float(np.percentile(err[valid], 95)))
            axes[4].set_title("Abs Error Heatmap (m)")
            fig.colorbar(im, ax=axes[4], fraction=0.046, pad=0.04)

        for ax in axes:
            ax.axis("off")

        fig.tight_layout()
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        return out

    @staticmethod
    def save_effects_panel(
        image: np.ndarray,
        depth: np.ndarray,
        out_path: str | Path,
        direction: str = "higher_is_closer",
    ) -> Path:
        """Render depth-based visual effects (bokeh blur, foreground mask, atmospheric fog)."""
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        blur = DepthEffects.background_blur(image, depth, direction=direction)
        fg, _ = DepthEffects.foreground_separation(image, depth, direction=direction)
        fog = DepthEffects.depth_fog(image, depth, direction=direction)

        fig, axes = plt.subplots(1, 4, figsize=(16, 4.0), dpi=150)
        axes[0].imshow(image)
        axes[0].set_title("Original RGB")
        axes[1].imshow(blur)
        axes[1].set_title("Depth Background Blur")
        axes[2].imshow(fg)
        axes[2].set_title("Depth Threshold Separation")
        axes[3].imshow(fog)
        axes[3].set_title("Depth Atmospheric Fog")
        for ax in axes:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        return out

    @staticmethod
    def save_pointcloud_preview(
        cloud: PointCloud,
        out_path: str | Path,
        max_display_points: int = 25_000,
    ) -> Path:
        """Render a two-view static 3D scatter preview of a PointCloud to PNG."""
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        pts = cloud.points
        cols = cloud.colors
        if len(pts) > max_display_points:
            step = max(1, len(pts) // max_display_points)
            pts = pts[::step][:max_display_points]
            cols = cols[::step][:max_display_points] if cols is not None else None

        c_arr = (cols.astype(np.float32) / 255.0) if cols is not None else pts[:, 2]

        fig = plt.figure(figsize=(11, 5), dpi=150)
        for idx, (elev, azim, title) in enumerate(
            [(15, -80, "Front-Angle View"), (75, -90, "Top-Down Frustum View")], start=1
        ):
            ax = fig.add_subplot(1, 2, idx, projection="3d")
            # Camera coordinates: X right, Y down, Z forward -> plot (X, Z, -Y) for upright view
            ax.scatter(pts[:, 0], pts[:, 2], -pts[:, 1], c=c_arr, s=0.8, alpha=0.85)
            ax.view_init(elev=elev, azim=azim)
            ax.set_xlabel("X")
            ax.set_ylabel("Z (Depth)")
            ax.set_zlabel("-Y (Up)")
            ax.set_title(title)

        scale_label = "Metric (m)" if cloud.is_metric else "Relative Scale (Non-Metric)"
        intr_label = "Approx FOV Intrinsics" if cloud.is_approximate_intrinsics else "Calibrated Intrinsics"
        fig.suptitle(f"DepthCore 3D Point Cloud Preview — {len(cloud.points):,} pts [{scale_label} | {intr_label}]")
        fig.tight_layout()
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        return out

    @staticmethod
    def save_performance_chart(rows: Sequence[BenchmarkRow], out_path: str | Path) -> Path:
        """Save a CPU vs CUDA throughput and P50 latency bar chart."""
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        labels = [f"{r.device}\n{r.precision}\n{r.resolution}px" for r in rows]
        ips = [r.images_per_sec for r in rows]
        p50 = [r.p50_latency_ms for r in rows]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5), dpi=150)
        x = np.arange(len(labels))
        ax1.bar(x, ips, color="#00bbf9")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, fontsize=8)
        ax1.set_ylabel("Images / sec")
        ax1.set_title("Throughput (Higher is Better)")
        ax1.grid(axis="y", alpha=0.3)

        ax2.bar(x, p50, color="#8338ec")
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, fontsize=8)
        ax2.set_ylabel("Latency (ms)")
        ax2.set_title("P50 Inference Latency (Lower is Better)")
        ax2.grid(axis="y", alpha=0.3)

        fig.tight_layout()
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        return out

    @staticmethod
    def save_benchmark_tables(
        rows: Sequence[BenchmarkRow],
        out_dir: str | Path,
        extra_summary: dict[str, Any] | None = None,
    ) -> dict[str, Path]:
        """Export benchmark results to JSON, CSV, and Markdown."""
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        json_path = d / "benchmark_results.json"
        csv_path = d / "benchmark_results.csv"
        md_path = d / "benchmark_report.md"

        payload = {
            "hardware": detect_hardware().to_dict(),
            "benchmarks": [r.to_dict() for r in rows],
            "summary": extra_summary or {},
        }
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        if rows:
            fieldnames = list(rows[0].to_dict().keys())
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for r in rows:
                    writer.writerow(r.to_dict())

        lines = [
            "# DepthCore Benchmark Report",
            "",
            "| Model | Device | Precision | Resolution | Load (ms) | P50 (ms) | P95 (ms) | IPS | Peak RAM (MB) | Peak VRAM (MB) | PointCloud (ms) |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in rows:
            lines.append(
                f"| {r.model_id} | {r.device} | {r.precision} | {r.resolution} | "
                f"{r.load_time_ms:.1f} | {r.p50_latency_ms:.1f} | {r.p95_latency_ms:.1f} | "
                f"{r.images_per_sec:.2f} | {r.peak_ram_mb:.1f} | {r.peak_vram_mb:.1f} | {r.pointcloud_ms:.1f} |"
            )
        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return {"json": json_path, "csv": csv_path, "markdown": md_path}


def save_rgb_image(rgb: np.ndarray, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB").save(out)
    return out
