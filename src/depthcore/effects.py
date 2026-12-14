"""Depth-based image processing effects (bokeh blur, depth masking, fog, colormaps)."""

from __future__ import annotations

import cv2
import numpy as np

from depthcore.exceptions import InvalidInputError
from depthcore.processing import RelativeDepthProcessor


def _to_focus_score(
    depth: np.ndarray,
    direction: str = "higher_is_closer",
) -> np.ndarray:
    """Normalize depth into [0, 1] where 0.0 is nearest and 1.0 is farthest."""
    if direction == "higher_is_closer":
        # Disparity / inverse depth: high value = close -> invert so 0=close, 1=far
        return RelativeDepthProcessor.normalize(depth, invert=True)
    if direction == "higher_is_farther":
        return RelativeDepthProcessor.normalize(depth, invert=False)
    raise InvalidInputError(
        f"Unknown direction {direction!r}; expected 'higher_is_closer' or 'higher_is_farther'."
    )


class DepthEffects:
    """Image processing effects driven by monocular depth maps.

    Note: Threshold masking and foreground/background separation operate purely
    on estimated depth values and do not constitute semantic segmentation.
    """

    @staticmethod
    def background_blur(
        image: np.ndarray,
        depth: np.ndarray,
        focal_depth: float = 0.25,
        focal_range: float = 0.15,
        blur_strength: float = 21.0,
        direction: str = "higher_is_closer",
    ) -> np.ndarray:
        """Apply depth-aware background blur centered around ``focal_depth`` (in [0, 1] near-to-far)."""
        rgb = np.asarray(image, dtype=np.uint8)
        d = np.asarray(depth, dtype=np.float32)
        if rgb.ndim != 3 or rgb.shape[:2] != d.shape:
            raise InvalidInputError("image (H, W, 3) and depth (H, W) shapes must match.")
        if not (0.0 <= focal_depth <= 1.0):
            raise InvalidInputError(f"focal_depth must be in [0, 1], got {focal_depth}.")
        if focal_range < 0.0:
            raise InvalidInputError(f"focal_range must be >= 0, got {focal_range}.")

        dist_norm = _to_focus_score(d, direction=direction)
        coc = np.clip((np.abs(dist_norm - focal_depth) - focal_range) / max(1.0 - focal_range, 1e-4), 0.0, 1.0)
        coc = cv2.GaussianBlur(coc.astype(np.float32), (11, 11), 2.0)

        k_mid = max(3, int(round(blur_strength * 0.5)) | 1)
        k_far = max(5, int(round(blur_strength)) | 1)
        blur_mid = cv2.GaussianBlur(rgb, (k_mid, k_mid), 0)
        blur_far = cv2.GaussianBlur(rgb, (k_far, k_far), 0)

        w_far = np.clip((coc - 0.35) / 0.65, 0.0, 1.0)[..., None]
        w_mid = np.clip(coc / 0.35, 0.0, 1.0)[..., None]

        out = rgb.astype(np.float32) * (1.0 - w_mid) + blur_mid.astype(np.float32) * w_mid
        out = out * (1.0 - w_far) + blur_far.astype(np.float32) * w_far
        return np.clip(np.round(out), 0, 255).astype(np.uint8)

    @staticmethod
    def threshold_mask(
        depth: np.ndarray,
        threshold: float = 0.45,
        direction: str = "higher_is_closer",
        keep: str = "foreground",
    ) -> np.ndarray:
        """Create a binary mask from a normalized depth threshold (not semantic segmentation)."""
        if not (0.0 <= threshold <= 1.0):
            raise InvalidInputError(f"threshold must be in [0, 1], got {threshold}.")
        dist_norm = _to_focus_score(depth, direction=direction)
        if keep == "foreground":
            return dist_norm <= threshold
        if keep == "background":
            return dist_norm > threshold
        raise InvalidInputError(f"keep must be 'foreground' or 'background', got {keep!r}.")

    @staticmethod
    def foreground_separation(
        image: np.ndarray,
        depth: np.ndarray,
        threshold: float = 0.45,
        direction: str = "higher_is_closer",
        background_color: tuple[int, int, int] = (18, 22, 30),
        feather_px: int = 7,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Separate foreground from background using a depth threshold mask."""
        rgb = np.asarray(image, dtype=np.uint8)
        fg_mask = DepthEffects.threshold_mask(depth, threshold=threshold, direction=direction, keep="foreground")
        alpha = fg_mask.astype(np.float32)
        if feather_px >= 3:
            k = feather_px | 1
            alpha = cv2.GaussianBlur(alpha, (k, k), 0)
        bg = np.zeros_like(rgb, dtype=np.float32)
        bg[:, :, 0] = background_color[0]
        bg[:, :, 1] = background_color[1]
        bg[:, :, 2] = background_color[2]
        out = rgb.astype(np.float32) * alpha[..., None] + bg * (1.0 - alpha[..., None])
        return np.clip(np.round(out), 0, 255).astype(np.uint8), fg_mask

    @staticmethod
    def depth_fog(
        image: np.ndarray,
        depth: np.ndarray,
        fog_color: tuple[int, int, int] = (210, 222, 232),
        density: float = 0.75,
        direction: str = "higher_is_closer",
    ) -> np.ndarray:
        """Blend atmospheric fog proportionally to normalized distance."""
        if not (0.0 <= density <= 1.0):
            raise InvalidInputError(f"density must be in [0, 1], got {density}.")
        rgb = np.asarray(image, dtype=np.uint8)
        dist_norm = _to_focus_score(depth, direction=direction)
        fog_factor = np.clip((dist_norm**1.3) * density, 0.0, 1.0)[..., None]
        fog = np.array(fog_color, dtype=np.float32).reshape(1, 1, 3)
        out = rgb.astype(np.float32) * (1.0 - fog_factor) + fog * fog_factor
        return np.clip(np.round(out), 0, 255).astype(np.uint8)

    @staticmethod
    def color_map(
        depth: np.ndarray,
        colormap: str = "inferno",
        percentile_range: tuple[float, float] = (2.0, 98.0),
        invert: bool = False,
    ) -> np.ndarray:
        """Render a depth map using a color palette."""
        return RelativeDepthProcessor.colorize(
            depth=depth,
            colormap=colormap,
            percentile_range=percentile_range,
            invert=invert,
        )
