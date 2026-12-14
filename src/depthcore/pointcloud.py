"""RGB-D 3D point cloud generation, filtering, downsampling, and export."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from depthcore.exceptions import InvalidInputError
from depthcore.geometry import CameraIntrinsics
from depthcore.logging_utils import get_logger

_LOGGER = get_logger("depthcore.pointcloud")


@dataclass
class PointCloud:
    """3D point cloud container with optional RGB colors and scale provenance."""

    points: np.ndarray  # (N, 3) float32
    colors: np.ndarray | None = None  # (N, 3) uint8
    is_metric: bool = False
    is_approximate_intrinsics: bool = True
    metadata: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        pts = np.asarray(self.points, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise InvalidInputError(f"Expected points shape (N, 3), got {pts.shape}.")
        self.points = np.ascontiguousarray(pts)
        if self.colors is not None:
            cols = np.asarray(self.colors, dtype=np.uint8)
            if cols.shape != pts.shape:
                raise InvalidInputError(
                    f"colors shape {cols.shape} must match points shape {pts.shape}."
                )
            self.colors = np.ascontiguousarray(cols)

    @property
    def num_points(self) -> int:
        return int(self.points.shape[0])

    def voxel_downsample(self, voxel_size: float) -> PointCloud:
        """Downsample point cloud by averaging points (and colors) within cubic voxels."""
        if voxel_size <= 0.0:
            raise InvalidInputError(f"voxel_size must be positive, got {voxel_size}.")
        if self.num_points == 0:
            return PointCloud(
                points=self.points.copy(),
                colors=None if self.colors is None else self.colors.copy(),
                is_metric=self.is_metric,
                is_approximate_intrinsics=self.is_approximate_intrinsics,
                metadata=dict(self.metadata or {}),
            )

        coords = np.floor(self.points / float(voxel_size)).astype(np.int64)
        _, inverse, counts = np.unique(coords, axis=0, return_inverse=True, return_counts=True)
        n_voxels = len(counts)

        sum_pts = np.zeros((n_voxels, 3), dtype=np.float64)
        np.add.at(sum_pts, inverse, self.points)
        new_pts = (sum_pts / counts[:, None]).astype(np.float32)

        new_cols = None
        if self.colors is not None:
            sum_cols = np.zeros((n_voxels, 3), dtype=np.float64)
            np.add.at(sum_cols, inverse, self.colors)
            new_cols = np.clip(np.round(sum_cols / counts[:, None]), 0, 255).astype(np.uint8)

        meta = dict(self.metadata or {})
        meta["voxel_size"] = float(voxel_size)
        return PointCloud(
            points=new_pts,
            colors=new_cols,
            is_metric=self.is_metric,
            is_approximate_intrinsics=self.is_approximate_intrinsics,
            metadata=meta,
        )

    def remove_statistical_outliers(
        self,
        k_neighbors: int = 16,
        std_ratio: float = 2.0,
    ) -> PointCloud:
        """Filter sparse outlier points based on mean k-nearest-neighbor distance."""
        if k_neighbors < 1 or std_ratio <= 0.0:
            raise InvalidInputError("Require k_neighbors >= 1 and std_ratio > 0.")
        if self.num_points <= k_neighbors:
            return PointCloud(
                points=self.points.copy(),
                colors=None if self.colors is None else self.colors.copy(),
                is_metric=self.is_metric,
                is_approximate_intrinsics=self.is_approximate_intrinsics,
                metadata=dict(self.metadata or {}),
            )

        tree = cKDTree(self.points)
        dists, _ = tree.query(self.points, k=k_neighbors + 1)
        mean_dists = np.mean(dists[:, 1:], axis=1)
        mu = float(np.mean(mean_dists))
        sigma = float(np.std(mean_dists))
        keep = mean_dists <= (mu + std_ratio * sigma)

        meta = dict(self.metadata or {})
        meta["outlier_removed_count"] = int(np.sum(~keep))
        return PointCloud(
            points=self.points[keep],
            colors=None if self.colors is None else self.colors[keep],
            is_metric=self.is_metric,
            is_approximate_intrinsics=self.is_approximate_intrinsics,
            metadata=meta,
        )

    def save(self, path: str | Path, binary: bool = True) -> Path:
        """Export point cloud to ``.ply``, ``.xyz``, or ``.npz``."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        ext = out.suffix.lower()

        if ext == ".npz":
            payload: dict[str, Any] = {
                "points": self.points,
                "is_metric": np.array(self.is_metric),
                "is_approximate_intrinsics": np.array(self.is_approximate_intrinsics),
            }
            if self.colors is not None:
                payload["colors"] = self.colors
            np.savez_compressed(out, **payload)
            return out

        if ext == ".xyz":
            if self.colors is not None:
                data = np.hstack([self.points, self.colors.astype(np.float32)])
                fmt = ["%.6f", "%.6f", "%.6f", "%d", "%d", "%d"]
            else:
                data = self.points
                fmt = ["%.6f", "%.6f", "%.6f"]
            np.savetxt(out, data, fmt=fmt)
            return out

        if ext == ".ply":
            self._write_ply(out, binary=binary)
            return out

        raise InvalidInputError(f"Unsupported point cloud format {ext!r}. Use .ply, .xyz, or .npz.")

    def _write_ply(self, out: Path, binary: bool = True) -> None:
        has_color = self.colors is not None
        n = self.num_points
        fmt_str = "binary_little_endian 1.0" if binary else "ascii 1.0"
        header_lines = [
            "ply",
            f"format {fmt_str}",
            f"comment DepthCore is_metric={self.is_metric} is_approximate_intrinsics={self.is_approximate_intrinsics}",
            f"element vertex {n}",
            "property float x",
            "property float y",
            "property float z",
        ]
        if has_color:
            header_lines.extend(
                [
                    "property uchar red",
                    "property uchar green",
                    "property uchar blue",
                ]
            )
        header_lines.append("end_header\n")
        header = "\n".join(header_lines).encode("ascii")

        if binary:
            if has_color:
                dtype = np.dtype(
                    [
                        ("x", "<f4"),
                        ("y", "<f4"),
                        ("z", "<f4"),
                        ("red", "u1"),
                        ("green", "u1"),
                        ("blue", "u1"),
                    ]
                )
                buf = np.empty(n, dtype=dtype)
                buf["x"] = self.points[:, 0]
                buf["y"] = self.points[:, 1]
                buf["z"] = self.points[:, 2]
                buf["red"] = self.colors[:, 0]
                buf["green"] = self.colors[:, 1]
                buf["blue"] = self.colors[:, 2]
            else:
                dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4")])
                buf = np.empty(n, dtype=dtype)
                buf["x"] = self.points[:, 0]
                buf["y"] = self.points[:, 1]
                buf["z"] = self.points[:, 2]
            with open(out, "wb") as f:
                f.write(header)
                f.write(buf.tobytes())
        else:
            with open(out, "wb") as f:
                f.write(header)
                if n > 0:
                    if has_color:
                        arr = np.hstack([self.points, self.colors.astype(np.float32)])
                        np.savetxt(f, arr, fmt=["%.6f", "%.6f", "%.6f", "%d", "%d", "%d"])
                    else:
                        np.savetxt(f, self.points, fmt=["%.6f", "%.6f", "%.6f"])

    def to_open3d(self) -> Any:
        """Optionally convert to ``open3d.geometry.PointCloud`` if Open3D is installed."""
        try:
            import open3d as o3d
        except ImportError as exc:
            raise ImportError(
                "Optional dependency 'open3d' is not installed. Install with `pip install depthcore[open3d]`."
            ) from exc
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(self.points.astype(np.float64))
        if self.colors is not None:
            pcd.colors = o3d.utility.Vector3dVector(self.colors.astype(np.float64) / 255.0)
        return pcd


class PointCloudGenerator:
    """Generate 3D XYZ or RGB point clouds from depth maps and camera intrinsics."""

    @staticmethod
    def from_depth(
        depth: np.ndarray,
        image: np.ndarray | None = None,
        intrinsics: CameraIntrinsics | None = None,
        fov_x_deg: float = 60.0,
        is_metric: bool = False,
        depth_min: float | None = None,
        depth_max: float | None = None,
        stride: int = 1,
        max_points: int | None = None,
        voxel_size: float | None = None,
        remove_outliers: bool = False,
        valid_mask: np.ndarray | None = None,
    ) -> PointCloud:
        """Back-project a depth map into a 3D point cloud.

        If ``intrinsics`` is ``None``, approximate pinhole intrinsics are derived
        from ``fov_x_deg`` and tagged ``is_approximate_intrinsics=True``.
        If ``is_metric`` is ``False``, the output is explicitly tagged as a
        non-metric relative reconstruction.
        """
        d = np.asarray(depth, dtype=np.float32)
        if d.ndim != 2:
            raise InvalidInputError(f"Expected 2D depth map, got shape {d.shape}.")
        h, w = d.shape

        if intrinsics is None:
            cam = CameraIntrinsics.from_fov(width=w, height=h, fov_x_deg=fov_x_deg)
        else:
            cam = intrinsics if (intrinsics.width == w and intrinsics.height == h) else intrinsics.scale(w, h)

        if not is_metric:
            _LOGGER.warning(
                "Generating point cloud from relative (non-metric) depth; 3D coordinates are not metric meters."
            )
        if cam.is_approximate:
            _LOGGER.warning(
                "Using approximate FOV camera intrinsics (%s); physical metric accuracy is not guaranteed.",
                cam.source,
            )

        mask = np.isfinite(d) & (d > 0.0)
        if depth_min is not None:
            mask &= d >= float(depth_min)
        if depth_max is not None:
            mask &= d <= float(depth_max)
        if valid_mask is not None:
            vm = np.asarray(valid_mask, dtype=bool)
            if vm.shape != d.shape:
                raise InvalidInputError("valid_mask shape must match depth shape.")
            mask &= vm

        points, rows_v, cols_u = cam.backproject(d, valid_mask=mask, stride=stride)

        colors = None
        if image is not None:
            rgb = np.asarray(image, dtype=np.uint8)
            if rgb.ndim != 3 or rgb.shape[:2] != (h, w) or rgb.shape[2] < 3:
                raise InvalidInputError(
                    f"image shape {rgb.shape} must match depth shape ({h}, {w}, 3)."
                )
            colors = np.ascontiguousarray(rgb[rows_v, cols_u, :3])

        if max_points is not None and points.shape[0] > max_points:
            step = max(1, points.shape[0] // max_points)
            idx = np.arange(0, points.shape[0], step)[:max_points]
            points = points[idx]
            if colors is not None:
                colors = colors[idx]

        cloud = PointCloud(
            points=points,
            colors=colors,
            is_metric=is_metric,
            is_approximate_intrinsics=cam.is_approximate,
            metadata={
                "intrinsics": cam.to_dict(),
                "stride": stride,
            },
        )
        if voxel_size is not None and voxel_size > 0.0:
            cloud = cloud.voxel_downsample(voxel_size=voxel_size)
        if remove_outliers:
            cloud = cloud.remove_statistical_outliers()
        return cloud
