"""Relative depth processing, metric validation, alignment, and depth map refinement."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import matplotlib
import numpy as np
from scipy import ndimage

from depthcore.exceptions import InvalidInputError


class RelativeDepthProcessor:
    """Operations for relative depth normalization, inversion, masking, and alignment.

    Relative depth values do not correspond to physical meters or centimeters
    unless explicitly aligned using external scale/reference calibration.
    """

    @staticmethod
    def mask_invalid(
        depth: np.ndarray,
        min_valid: float | None = None,
        max_valid: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Identify finite depths within optional bounds and zero out invalid pixels."""
        arr = np.asarray(depth, dtype=np.float32)
        if arr.ndim != 2:
            raise InvalidInputError(f"Expected 2D depth map, got shape {arr.shape}.")
        mask = np.isfinite(arr)
        if min_valid is not None:
            mask &= arr >= float(min_valid)
        if max_valid is not None:
            mask &= arr <= float(max_valid)
        cleaned = np.where(mask, arr, 0.0).astype(np.float32)
        return cleaned, mask

    @staticmethod
    def clip_depth(
        depth: np.ndarray,
        min_val: float | None = None,
        max_val: float | None = None,
    ) -> np.ndarray:
        """Clip finite depth values to [min_val, max_val] while preserving NaNs."""
        arr = np.asarray(depth, dtype=np.float32).copy()
        if arr.ndim != 2:
            raise InvalidInputError(f"Expected 2D depth map, got shape {arr.shape}.")
        finite = np.isfinite(arr)
        if min_val is not None:
            arr[finite] = np.maximum(arr[finite], float(min_val))
        if max_val is not None:
            arr[finite] = np.minimum(arr[finite], float(max_val))
        return arr

    @staticmethod
    def normalize(
        depth: np.ndarray,
        valid_mask: np.ndarray | None = None,
        percentile_range: tuple[float, float] = (2.0, 98.0),
        invert: bool = False,
    ) -> np.ndarray:
        """Normalize a relative depth map into [0.0, 1.0] using robust percentiles."""
        arr = np.asarray(depth, dtype=np.float32)
        if arr.ndim != 2:
            raise InvalidInputError(f"Expected 2D depth map, got shape {arr.shape}.")
        mask = np.isfinite(arr)
        if valid_mask is not None:
            vm = np.asarray(valid_mask, dtype=bool)
            if vm.shape != arr.shape:
                raise InvalidInputError("valid_mask shape must match depth shape.")
            mask &= vm

        if not np.any(mask):
            return np.zeros_like(arr, dtype=np.float32)

        p_low, p_high = percentile_range
        if not (0.0 <= p_low < p_high <= 100.0):
            raise InvalidInputError(f"Invalid percentile_range: {percentile_range}")

        valid_vals = arr[mask]
        lo = float(np.percentile(valid_vals, p_low))
        hi = float(np.percentile(valid_vals, p_high))
        if hi - lo < 1e-8:
            norm = np.zeros_like(arr, dtype=np.float32)
            norm[mask] = 0.5
        else:
            norm = np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
            norm[~mask] = 0.0

        if invert:
            norm = np.where(mask, 1.0 - norm, 0.0).astype(np.float32)
        return norm

    @staticmethod
    def inverse_to_relative_depth(
        disparity: np.ndarray,
        eps: float = 1e-6,
        max_depth: float | None = None,
    ) -> np.ndarray:
        """Convert inverse depth / disparity (higher=closer) to relative depth (higher=farther).

        Note: Output remains relative (dimensionless) unless calibrated.
        """
        disp = np.asarray(disparity, dtype=np.float32)
        if disp.ndim != 2:
            raise InvalidInputError(f"Expected 2D disparity map, got shape {disp.shape}.")
        valid = np.isfinite(disp) & (disp > eps)
        out = np.zeros_like(disp, dtype=np.float32)
        out[valid] = 1.0 / np.maximum(disp[valid], eps)
        if max_depth is not None:
            out[valid] = np.minimum(out[valid], float(max_depth))
        return out

    @staticmethod
    def colorize(
        depth: np.ndarray,
        colormap: str = "inferno",
        valid_mask: np.ndarray | None = None,
        percentile_range: tuple[float, float] = (2.0, 98.0),
        invert: bool = False,
    ) -> np.ndarray:
        """Render a 2D depth map into an RGB uint8 visualization using a Matplotlib colormap."""
        norm = RelativeDepthProcessor.normalize(
            depth,
            valid_mask=valid_mask,
            percentile_range=percentile_range,
            invert=invert,
        )
        try:
            cmap = matplotlib.colormaps[colormap]
        except KeyError as exc:
            raise InvalidInputError(f"Unknown colormap: {colormap!r}") from exc
        rgba = cmap(norm)
        rgb = np.clip(np.round(rgba[:, :, :3] * 255.0), 0, 255).astype(np.uint8)
        if valid_mask is not None:
            vm = np.asarray(valid_mask, dtype=bool)
            rgb[~vm] = 0
        return np.ascontiguousarray(rgb)

    @staticmethod
    def align_scale_and_shift(
        prediction: np.ndarray,
        reference: np.ndarray,
        valid_mask: np.ndarray | None = None,
        method: str = "least_squares",
    ) -> tuple[np.ndarray, float, float]:
        """Align a relative depth prediction to a reference depth via scale and shift.

        Requires external reference or ground-truth depth values; this is an explicit
        calibration step rather than uncalibrated metric prediction.
        """
        pred = np.asarray(prediction, dtype=np.float64)
        ref = np.asarray(reference, dtype=np.float64)
        if pred.shape != ref.shape or pred.ndim != 2:
            raise InvalidInputError("prediction and reference must be 2D arrays of matching shape.")
        mask = np.isfinite(pred) & np.isfinite(ref) & (ref > 0.0)
        if valid_mask is not None:
            mask &= np.asarray(valid_mask, dtype=bool)
        if np.sum(mask) < 2:
            raise InvalidInputError("At least 2 valid pixels are required for scale/shift alignment.")

        p = pred[mask]
        r = ref[mask]

        if method == "least_squares":
            # Solve min_{s, t} || s * p + t - r ||_2^2
            a_mat = np.stack([p, np.ones_like(p)], axis=1)
            sol, _, _, _ = np.linalg.lstsq(a_mat, r, rcond=None)
            scale, shift = float(sol[0]), float(sol[1])
            if scale < 0.0:
                # Guard against degenerate negative scale if correlation is inverted
                scale = float(np.median(r) / max(float(np.median(p)), 1e-8))
                shift = 0.0
        elif method == "median_scale":
            med_p = float(np.median(p))
            if abs(med_p) < 1e-8:
                raise InvalidInputError("Median prediction is near zero; cannot compute median scale.")
            scale = float(np.median(r)) / med_p
            shift = 0.0
        else:
            raise InvalidInputError(
                f"Unknown alignment method {method!r}. Expected 'least_squares' or 'median_scale'."
            )

        aligned = (pred * scale + shift).astype(np.float32)
        return aligned, scale, shift


class MetricDepthProcessor:
    """Range validation and cleaning for metric depth predictions (in meters)."""

    @staticmethod
    def validate_and_clip(
        depth_meters: np.ndarray,
        min_depth_m: float = 0.05,
        max_depth_m: float = 80.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Validate metric depth in meters and return clipped map + valid boolean mask."""
        if min_depth_m <= 0.0 or max_depth_m <= min_depth_m:
            raise InvalidInputError(
                f"Require 0 < min_depth_m < max_depth_m, got [{min_depth_m}, {max_depth_m}]."
            )
        arr = np.asarray(depth_meters, dtype=np.float32)
        if arr.ndim != 2:
            raise InvalidInputError(f"Expected 2D depth map, got shape {arr.shape}.")
        valid = np.isfinite(arr) & (arr >= float(min_depth_m)) & (arr <= float(max_depth_m))
        clipped = np.where(valid, np.clip(arr, float(min_depth_m), float(max_depth_m)), 0.0).astype(
            np.float32
        )
        return clipped, valid


@dataclass(frozen=True)
class DiscontinuityResult:
    """Output of depth discontinuity detection."""

    edge_mask: np.ndarray
    gradient_magnitude: np.ndarray
    threshold_used: float


class DepthRefiner:
    """Spatial depth map filtering, invalid-region interpolation, and edge detection.

    Note: Spatial refinement improves visual smoothness and suppresses sensor/model
    jitter, but does not universally improve quantitative accuracy against ground truth.
    """

    @staticmethod
    def median_filter(depth: np.ndarray, kernel_size: int = 5) -> np.ndarray:
        """Apply a 2D median filter to suppress isolated depth outliers."""
        if kernel_size < 3 or kernel_size % 2 == 0:
            raise InvalidInputError(f"kernel_size must be an odd integer >= 3, got {kernel_size}.")
        arr = np.asarray(depth, dtype=np.float32)
        if arr.ndim != 2:
            raise InvalidInputError(f"Expected 2D depth map, got shape {arr.shape}.")
        if kernel_size <= 5:
            return cv2.medianBlur(arr, kernel_size).astype(np.float32)
        return ndimage.median_filter(arr, size=kernel_size).astype(np.float32)

    @staticmethod
    def bilateral_filter(
        depth: np.ndarray,
        d: int = 9,
        sigma_color: float | None = None,
        sigma_space: float = 7.0,
    ) -> np.ndarray:
        """Apply bilateral filtering directly on a float32 depth map."""
        arr = np.asarray(depth, dtype=np.float32)
        if arr.ndim != 2:
            raise InvalidInputError(f"Expected 2D depth map, got shape {arr.shape}.")
        finite = np.isfinite(arr)
        if not np.any(finite):
            return arr.copy()
        work = np.where(finite, arr, float(np.nanmedian(arr[finite]))).astype(np.float32)
        if sigma_color is None:
            span = float(np.percentile(work, 95) - np.percentile(work, 5))
            sigma_color = max(span * 0.08, 1e-4)
        filtered = cv2.bilateralFilter(work, d=d, sigmaColor=float(sigma_color), sigmaSpace=float(sigma_space))
        return np.where(finite, filtered, arr).astype(np.float32)

    @staticmethod
    def joint_bilateral_filter(
        depth: np.ndarray,
        guide_rgb: np.ndarray,
        radius: int = 4,
        sigma_color: float = 18.0,
        sigma_space: float = 4.0,
    ) -> np.ndarray:
        """Edge-aware RGB-guided joint bilateral smoothing of a 2D depth map."""
        arr = np.asarray(depth, dtype=np.float32)
        guide = np.asarray(guide_rgb, dtype=np.float32)
        if arr.ndim != 2:
            raise InvalidInputError(f"Expected 2D depth map, got shape {arr.shape}.")
        if guide.ndim != 3 or guide.shape[:2] != arr.shape:
            raise InvalidInputError(
                f"guide_rgb shape {guide.shape} must match depth shape {arr.shape} with 3 channels."
            )
        if radius < 1:
            raise InvalidInputError(f"radius must be >= 1, got {radius}.")

        h, w = arr.shape
        finite = np.isfinite(arr)
        work_d = np.where(finite, arr, 0.0)
        pad_d = np.pad(work_d, radius, mode="edge")
        pad_m = np.pad(finite.astype(np.float32), radius, mode="edge")
        pad_g = np.pad(guide, ((radius, radius), (radius, radius), (0, 0)), mode="edge")

        num = np.zeros((h, w), dtype=np.float32)
        den = np.zeros((h, w), dtype=np.float32)
        inv_2_space = -0.5 / max(sigma_space * sigma_space, 1e-6)
        inv_2_color = -0.5 / max(sigma_color * sigma_color, 1e-6)

        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                w_s = float(np.exp((dx * dx + dy * dy) * inv_2_space))
                y0, y1 = radius + dy, radius + dy + h
                x0, x1 = radius + dx, radius + dx + w
                diff = pad_g[y0:y1, x0:x1, :] - guide
                dist2 = np.sum(diff * diff, axis=2) / 3.0
                weight = w_s * np.exp(dist2 * inv_2_color) * pad_m[y0:y1, x0:x1]
                num += weight * pad_d[y0:y1, x0:x1]
                den += weight

        out = np.where(den > 1e-8, num / np.maximum(den, 1e-8), work_d).astype(np.float32)
        return np.where(finite, out, arr).astype(np.float32)

    @staticmethod
    def interpolate_invalid(
        depth: np.ndarray,
        valid_mask: np.ndarray | None = None,
        method: str = "nearest",
    ) -> np.ndarray:
        """Fill NaN/Inf or masked-out depth pixels using nearest-neighbor or Telea inpainting."""
        arr = np.asarray(depth, dtype=np.float32)
        if arr.ndim != 2:
            raise InvalidInputError(f"Expected 2D depth map, got shape {arr.shape}.")
        mask = np.isfinite(arr)
        if valid_mask is not None:
            mask &= np.asarray(valid_mask, dtype=bool)
        if np.all(mask):
            return arr.copy()
        if not np.any(mask):
            return np.zeros_like(arr, dtype=np.float32)

        if method == "nearest":
            _, indices = ndimage.distance_transform_edt(~mask, return_indices=True)
            return arr[tuple(indices)].astype(np.float32)

        if method == "inpaint":
            lo = float(np.min(arr[mask]))
            hi = float(np.max(arr[mask]))
            span = max(hi - lo, 1e-6)
            scaled = np.clip((np.where(mask, arr, lo) - lo) / span * 255.0, 0, 255).astype(np.uint8)
            inpaint_mask = (~mask).astype(np.uint8) * 255
            filled_u8 = cv2.inpaint(scaled, inpaint_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
            filled = filled_u8.astype(np.float32) / 255.0 * span + lo
            return np.where(mask, arr, filled).astype(np.float32)

        raise InvalidInputError(f"Unsupported interpolation method: {method!r}")

    @staticmethod
    def detect_discontinuities(
        depth: np.ndarray,
        gradient_threshold: float | None = None,
        percentile: float = 95.0,
    ) -> DiscontinuityResult:
        """Detect depth discontinuities using Sobel gradient magnitude."""
        arr = np.asarray(depth, dtype=np.float32)
        if arr.ndim != 2:
            raise InvalidInputError(f"Expected 2D depth map, got shape {arr.shape}.")
        clean = DepthRefiner.interpolate_invalid(arr, method="nearest")
        gx = cv2.Sobel(clean, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy = cv2.Sobel(clean, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        mag = np.sqrt(gx * gx + gy * gy).astype(np.float32)
        thresh = (
            float(gradient_threshold)
            if gradient_threshold is not None
            else float(np.percentile(mag, percentile))
        )
        edge_mask = mag >= thresh
        return DiscontinuityResult(
            edge_mask=edge_mask,
            gradient_magnitude=mag,
            threshold_used=thresh,
        )

    @classmethod
    def refine(
        cls,
        depth: np.ndarray,
        image: np.ndarray | None = None,
        method: str = "edge_aware",
        strength: float = 0.5,
        fill_invalid: bool = True,
        valid_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Run a configurable depth refinement pipeline.

        Args:
            depth: 2D float depth map.
            image: Optional RGB guide image (H, W, 3) for edge-aware filtering.
            method: ``"median"``, ``"bilateral"``, or ``"edge_aware"``.
            strength: Smoothing strength in [0.0, 1.0].
            fill_invalid: Whether to interpolate invalid pixels prior to filtering.
            valid_mask: Optional boolean mask of valid pixels.
        """
        if not (0.0 <= strength <= 1.0):
            raise InvalidInputError(f"strength must be in [0.0, 1.0], got {strength}.")
        work = np.asarray(depth, dtype=np.float32)
        if fill_invalid:
            work = cls.interpolate_invalid(work, valid_mask=valid_mask, method="nearest")
        if strength == 0.0:
            return work

        if method == "median":
            k = 3 if strength < 0.6 else 5
            filtered = cls.median_filter(work, kernel_size=k)
        elif method == "bilateral":
            d = 5 if strength < 0.4 else (9 if strength < 0.8 else 13)
            sigma_s = 3.0 + 9.0 * strength
            filtered = cls.bilateral_filter(work, d=d, sigma_space=sigma_s)
        elif method == "edge_aware":
            if image is not None:
                radius = max(2, int(round(2 + 4 * strength)))
                sigma_s = 2.0 + 5.0 * strength
                sigma_c = 12.0 + 18.0 * strength
                filtered = cls.joint_bilateral_filter(
                    work,
                    guide_rgb=image,
                    radius=radius,
                    sigma_color=sigma_c,
                    sigma_space=sigma_s,
                )
            else:
                sigma_s = 3.0 + 8.0 * strength
                filtered = cls.bilateral_filter(work, d=9, sigma_space=sigma_s)
        else:
            raise InvalidInputError(
                f"Unknown refinement method {method!r}. Expected 'median', 'bilateral', or 'edge_aware'."
            )

        blended = (1.0 - strength) * work + strength * filtered
        return blended.astype(np.float32)


def refinement_metadata(method: str, strength: float) -> dict[str, Any]:
    return {"method": method, "strength": float(strength)}
