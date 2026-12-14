"""Tests for pinhole camera geometry, 3D point cloud generation, and exports."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from depthcore.benchmarks import run_synthetic_geometry_suite
from depthcore.exceptions import CameraGeometryError
from depthcore.geometry import CameraIntrinsics
from depthcore.pointcloud import PointCloud, PointCloudGenerator


def test_camera_intrinsics_validation_and_scaling() -> None:
    with pytest.raises(CameraGeometryError):
        CameraIntrinsics(fx=0.0, fy=100.0, cx=50.0, cy=50.0, width=100, height=100)
    with pytest.raises(CameraGeometryError):
        CameraIntrinsics(fx=100.0, fy=100.0, cx=float("nan"), cy=50.0, width=100, height=100)

    cam = CameraIntrinsics.from_fov(width=640, height=480, fov_x_deg=60.0)
    assert cam.is_approximate is True
    assert cam.source == "approximate_fov"

    scaled = cam.scale(320, 240)
    assert pytest.approx(scaled.fx, rel=1e-6) == cam.fx * 0.5
    assert pytest.approx(scaled.cx, rel=1e-6) == cam.cx * 0.5
    assert scaled.width == 320 and scaled.height == 240


def test_projection_and_backprojection_roundtrip() -> None:
    cam = CameraIntrinsics(fx=300.0, fy=300.0, cx=40.0, cy=30.0, width=80, height=60)
    pts = np.array([[0.0, 0.0, 2.0], [0.5, -0.25, 4.0], [-0.4, 0.3, 3.0]], dtype=np.float64)
    uv, z = cam.project(pts)
    assert np.allclose(uv[0], [40.0, 30.0])
    assert np.allclose(z, [2.0, 4.0, 3.0])

    # Back-project a constant depth plane
    depth = np.full((60, 80), 2.5, dtype=np.float32)
    pts3d, rows, cols = cam.backproject(depth)
    assert pts3d.shape == (4800, 3)
    assert np.allclose(pts3d[:, 2], 2.5)
    # Center pixel (cx=40, cy=30) must map to X=0, Y=0
    center_idx = np.where((rows == 30) & (cols == 40))[0][0]
    assert np.allclose(pts3d[center_idx], [0.0, 0.0, 2.5], atol=1e-6)


def test_pointcloud_generation_filtering_and_exports(tmp_path: Path) -> None:
    h, w = 40, 50
    depth = np.full((h, w), 3.0, dtype=np.float32)
    depth[0, 0] = np.nan
    depth[0, 1] = -2.0
    depth[0, 2] = 50.0  # filtered by depth_max=10
    rgb = np.full((h, w, 3), 120, dtype=np.uint8)
    cam = CameraIntrinsics(fx=100.0, fy=100.0, cx=25.0, cy=20.0, width=w, height=h)

    cloud = PointCloudGenerator.from_depth(
        depth=depth,
        image=rgb,
        intrinsics=cam,
        is_metric=True,
        depth_min=0.5,
        depth_max=10.0,
        stride=1,
    )
    assert cloud.num_points == h * w - 3
    assert cloud.colors is not None
    assert cloud.is_metric is True
    assert cloud.is_approximate_intrinsics is False

    # Voxel downsampling reduces point count
    down = cloud.voxel_downsample(voxel_size=0.2)
    assert 0 < down.num_points < cloud.num_points

    # Statistical outlier removal removes distant outlier
    pts_with_outlier = np.vstack([cloud.points[:100], np.array([[100.0, 100.0, 100.0]], dtype=np.float32)])
    p_out = PointCloud(points=pts_with_outlier)
    cleaned = p_out.remove_statistical_outliers(k_neighbors=8, std_ratio=1.5)
    assert cleaned.num_points == 100

    # Save PLY (binary + ascii), XYZ, NPZ
    ply_bin = cloud.save(tmp_path / "scene_bin.ply", binary=True)
    ply_asc = cloud.save(tmp_path / "scene_asc.ply", binary=False)
    xyz = cloud.save(tmp_path / "scene.xyz")
    npz = cloud.save(tmp_path / "scene.npz")

    assert ply_bin.stat().st_size > 100
    assert "format ascii 1.0" in ply_asc.read_text(encoding="ascii", errors="ignore")
    assert xyz.stat().st_size > 100
    loaded = np.load(npz)
    assert loaded["points"].shape == cloud.points.shape
    assert bool(loaded["is_metric"]) is True


def test_synthetic_geometry_suite_all_pass() -> None:
    cases = run_synthetic_geometry_suite()
    assert len(cases) == 4
    assert all(c.passed for c in cases)
