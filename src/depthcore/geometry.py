"""Pinhole camera intrinsic geometry, projection, and 3D back-projection."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from depthcore.exceptions import CameraGeometryError


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera intrinsic parameters.

    Attributes:
        fx: Horizontal focal length in pixels.
        fy: Vertical focal length in pixels.
        cx: Principal point X coordinate in pixels.
        cy: Principal point Y coordinate in pixels.
        width: Image width in pixels.
        height: Image height in pixels.
        is_approximate: True when intrinsics were estimated from an assumed FOV
            rather than obtained from real camera calibration.
        source: Origin label (e.g., ``"calibrated"`` or ``"approximate_fov"``).
    """

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    is_approximate: bool = False
    source: str = "calibrated"

    def __post_init__(self) -> None:
        for name, val in (
            ("fx", self.fx),
            ("fy", self.fy),
            ("cx", self.cx),
            ("cy", self.cy),
        ):
            if not math.isfinite(val):
                raise CameraGeometryError(f"Camera parameter {name} must be finite, got {val}.")
        if self.fx <= 0.0 or self.fy <= 0.0:
            raise CameraGeometryError(
                f"Focal lengths fx and fy must be positive, got fx={self.fx}, fy={self.fy}."
            )
        if self.width <= 0 or self.height <= 0:
            raise CameraGeometryError(
                f"Image dimensions must be positive, got {self.width}x{self.height}."
            )

    @property
    def matrix(self) -> np.ndarray:
        """Return the 3x3 pinhole intrinsic matrix K."""
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    @property
    def inverse_matrix(self) -> np.ndarray:
        """Return the 3x3 inverse intrinsic matrix K^-1."""
        return np.array(
            [
                [1.0 / self.fx, 0.0, -self.cx / self.fx],
                [0.0, 1.0 / self.fy, -self.cy / self.fy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    @classmethod
    def from_matrix(
        cls,
        matrix: np.ndarray,
        width: int,
        height: int,
        is_approximate: bool = False,
        source: str = "calibrated",
    ) -> CameraIntrinsics:
        """Construct intrinsics from a 3x3 matrix K."""
        arr = np.asarray(matrix, dtype=np.float64)
        if arr.shape != (3, 3):
            raise CameraGeometryError(f"Expected 3x3 intrinsic matrix, got {arr.shape}.")
        return cls(
            fx=float(arr[0, 0]),
            fy=float(arr[1, 1]),
            cx=float(arr[0, 2]),
            cy=float(arr[1, 2]),
            width=int(width),
            height=int(height),
            is_approximate=is_approximate,
            source=source,
        )

    @classmethod
    def from_fov(
        cls,
        width: int,
        height: int,
        fov_x_deg: float = 60.0,
    ) -> CameraIntrinsics:
        """Estimate approximate pinhole intrinsics from an assumed horizontal FOV.

        Explicitly sets ``is_approximate=True``; physical measurement accuracy is
        not guaranteed without real camera calibration.
        """
        if not (1.0 <= fov_x_deg <= 175.0):
            raise CameraGeometryError(f"fov_x_deg must be in [1, 175], got {fov_x_deg}.")
        if width <= 0 or height <= 0:
            raise CameraGeometryError(f"Invalid dimensions {width}x{height}.")
        fx = (width / 2.0) / math.tan(math.radians(fov_x_deg) / 2.0)
        fy = fx
        return cls(
            fx=float(fx),
            fy=float(fy),
            cx=float(width) / 2.0,
            cy=float(height) / 2.0,
            width=int(width),
            height=int(height),
            is_approximate=True,
            source="approximate_fov",
        )

    def scale(self, new_width: int, new_height: int) -> CameraIntrinsics:
        """Scale intrinsic parameters to match a resized image resolution."""
        if new_width <= 0 or new_height <= 0:
            raise CameraGeometryError(
                f"Target dimensions must be positive, got {new_width}x{new_height}."
            )
        sx = float(new_width) / float(self.width)
        sy = float(new_height) / float(self.height)
        return CameraIntrinsics(
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=self.cx * sx,
            cy=self.cy * sy,
            width=int(new_width),
            height=int(new_height),
            is_approximate=self.is_approximate,
            source=self.source,
        )

    def project(self, points_3d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project 3D camera-frame coordinates (N, 3) onto 2D pixel coordinates (N, 2).

        Returns:
            Tuple of ``(pixels_uv, depths_z)``.
        """
        pts = np.asarray(points_3d, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise CameraGeometryError(f"Expected points_3d of shape (N, 3), got {pts.shape}.")
        z = pts[:, 2]
        if np.any(z <= 0.0) or not np.all(np.isfinite(pts)):
            raise CameraGeometryError("All 3D points must be finite and have positive depth Z > 0.")
        u = self.fx * (pts[:, 0] / z) + self.cx
        v = self.fy * (pts[:, 1] / z) + self.cy
        return np.stack([u, v], axis=-1), z

    def backproject(
        self,
        depth: np.ndarray,
        valid_mask: np.ndarray | None = None,
        stride: int = 1,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Back-project a 2D depth map (H, W) into 3D camera coordinates (N, 3).

        Returns:
            Tuple of ``(points_xyz, rows_v, cols_u)`` for all valid sampled pixels.
        """
        d = np.asarray(depth, dtype=np.float64)
        if d.ndim != 2:
            raise CameraGeometryError(f"Expected 2D depth map, got shape {d.shape}.")
        h, w = d.shape
        if h != self.height or w != self.width:
            raise CameraGeometryError(
                f"Depth map size {w}x{h} does not match intrinsics size {self.width}x{self.height}."
            )
        if stride < 1:
            raise CameraGeometryError(f"stride must be >= 1, got {stride}.")

        d_sub = d[::stride, ::stride]
        rows = np.arange(0, h, stride, dtype=np.int32)
        cols = np.arange(0, w, stride, dtype=np.int32)
        uu, vv = np.meshgrid(cols, rows)

        mask = np.isfinite(d_sub) & (d_sub > 0.0)
        if valid_mask is not None:
            vm = np.asarray(valid_mask, dtype=bool)
            if vm.shape != d.shape:
                raise CameraGeometryError(
                    f"valid_mask shape {vm.shape} does not match depth shape {d.shape}."
                )
            mask &= vm[::stride, ::stride]

        z = d_sub[mask]
        u = uu[mask].astype(np.float64)
        v = vv[mask].astype(np.float64)

        x = (u - self.cx) * z / self.fx
        y = (v - self.cy) * z / self.fy
        points = np.stack([x, y, z], axis=-1).astype(np.float32)
        return points, v.astype(np.int32), u.astype(np.int32)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
