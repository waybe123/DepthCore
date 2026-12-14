"""Depth accuracy and temporal consistency evaluation metrics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np
from scipy.stats import spearmanr

from depthcore.exceptions import InvalidInputError
from depthcore.processing import RelativeDepthProcessor


@dataclass(frozen=True)
class DepthMetrics:
    """Quantitative depth evaluation metrics against ground-truth depth."""

    abs_rel: float
    sq_rel: float
    rmse: float
    rmse_log: float
    silog: float
    delta1: float
    delta2: float
    delta3: float
    spearman_rho: float
    valid_pixel_count: int
    alignment_method: str
    scale_factor: float | None = None
    shift_offset: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TemporalMetrics:
    """Quantitative temporal consistency metrics across a video sequence."""

    frame_count: int
    frame_to_frame_variation: float
    motion_aligned_consistency: float | None
    temporal_flicker_index: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DepthEvaluator:
    """Compute standard depth estimation accuracy and temporal consistency metrics.

    Note: When evaluating relative (or inverse-depth) predictions against metric
    ground truth, an explicit alignment step (``median_scale`` or
    ``least_squares_scale_shift``) is required. Aligned results are explicitly
    tagged and must not be reported as uncalibrated metric depth accuracy.
    """

    @staticmethod
    def evaluate(
        prediction: np.ndarray,
        ground_truth: np.ndarray,
        valid_mask: np.ndarray | None = None,
        min_depth: float = 1e-3,
        max_depth: float | None = None,
        prediction_is_inverse: bool = False,
        alignment: str = "least_squares_scale_shift",
    ) -> DepthMetrics:
        """Compute accuracy metrics comparing predicted depth to ground-truth depth."""
        pred = np.asarray(prediction, dtype=np.float64)
        gt = np.asarray(ground_truth, dtype=np.float64)
        if pred.shape != gt.shape or pred.ndim != 2:
            raise InvalidInputError(
                f"prediction shape {pred.shape} and ground_truth shape {gt.shape} must be matching 2D arrays."
            )

        mask = np.isfinite(pred) & np.isfinite(gt) & (gt >= float(min_depth))
        if max_depth is not None:
            mask &= gt <= float(max_depth)
        if valid_mask is not None:
            vm = np.asarray(valid_mask, dtype=bool)
            if vm.shape != gt.shape:
                raise InvalidInputError("valid_mask shape must match ground_truth shape.")
            mask &= vm

        if np.sum(mask) < 2:
            raise InvalidInputError("Fewer than 2 valid pixels available for depth evaluation.")

        if prediction_is_inverse:
            # Convert relative inverse depth (higher=closer) into relative depth (higher=farther)
            # or align disparity to 1/gt in least-squares space; here we invert positive disparity
            # or allow least-squares in inverse space if needed. Standard MiDaS/DepthAnything eval:
            # first convert positive prediction or align disparity to inverse GT, then invert.
            if alignment == "least_squares_disparity":
                inv_gt = 1.0 / np.maximum(gt, float(min_depth))
                aligned_inv, s, t = RelativeDepthProcessor.align_scale_and_shift(
                    pred.astype(np.float32),
                    inv_gt.astype(np.float32),
                    valid_mask=mask,
                    method="least_squares",
                )
                pred_eval = 1.0 / np.maximum(aligned_inv.astype(np.float64), 1e-4)
                scale_used: float | None = s
                shift_used: float | None = t
            else:
                pred_pos = RelativeDepthProcessor.inverse_to_relative_depth(
                    pred.astype(np.float32), eps=1e-4
                ).astype(np.float64)
                pred_eval, scale_used, shift_used = DepthEvaluator._apply_alignment(
                    pred_pos, gt, mask, alignment
                )
        else:
            pred_eval, scale_used, shift_used = DepthEvaluator._apply_alignment(
                pred, gt, mask, alignment
            )

        # Rank correlation on raw prediction (signed based on convention)
        raw_p = -pred[mask] if prediction_is_inverse else pred[mask]
        rho_val = float(spearmanr(raw_p, gt[mask]).statistic)
        if not np.isfinite(rho_val):
            rho_val = 0.0

        p = np.maximum(pred_eval[mask], float(min_depth))
        g = np.maximum(gt[mask], float(min_depth))
        if max_depth is not None:
            p = np.minimum(p, float(max_depth))

        abs_rel = float(np.mean(np.abs(p - g) / g))
        sq_rel = float(np.mean(((p - g) ** 2) / g))
        rmse = float(np.sqrt(np.mean((p - g) ** 2)))
        log_diff = np.log(p) - np.log(g)
        rmse_log = float(np.sqrt(np.mean(log_diff**2)))
        silog = float(np.sqrt(np.mean(log_diff**2) - (np.mean(log_diff) ** 2)) * 100.0)

        thresh = np.maximum(g / p, p / g)
        delta1 = float(np.mean(thresh < 1.25))
        delta2 = float(np.mean(thresh < (1.25**2)))
        delta3 = float(np.mean(thresh < (1.25**3)))

        return DepthMetrics(
            abs_rel=round(abs_rel, 6),
            sq_rel=round(sq_rel, 6),
            rmse=round(rmse, 6),
            rmse_log=round(rmse_log, 6),
            silog=round(silog, 6),
            delta1=round(delta1, 6),
            delta2=round(delta2, 6),
            delta3=round(delta3, 6),
            spearman_rho=round(rho_val, 6),
            valid_pixel_count=int(np.sum(mask)),
            alignment_method=alignment,
            scale_factor=round(scale_used, 6) if scale_used is not None else None,
            shift_offset=round(shift_used, 6) if shift_used is not None else None,
        )

    @staticmethod
    def _apply_alignment(
        pred: np.ndarray,
        gt: np.ndarray,
        mask: np.ndarray,
        alignment: str,
    ) -> tuple[np.ndarray, float | None, float | None]:
        if alignment == "none":
            return pred, None, None
        if alignment == "median_scale":
            aligned, s, t = RelativeDepthProcessor.align_scale_and_shift(
                pred.astype(np.float32),
                gt.astype(np.float32),
                valid_mask=mask,
                method="median_scale",
            )
            return aligned.astype(np.float64), s, t
        if alignment == "least_squares_scale_shift":
            aligned, s, t = RelativeDepthProcessor.align_scale_and_shift(
                pred.astype(np.float32),
                gt.astype(np.float32),
                valid_mask=mask,
                method="least_squares",
            )
            return aligned.astype(np.float64), s, t
        raise InvalidInputError(
            f"Unknown alignment {alignment!r}. Expected 'none', 'median_scale', "
            "'least_squares_scale_shift', or 'least_squares_disparity'."
        )

    @staticmethod
    def evaluate_temporal_sequence(
        depths: Sequence[np.ndarray],
        frames_rgb: Sequence[np.ndarray] | None = None,
    ) -> TemporalMetrics:
        """Measure frame-to-frame variation, motion-aligned consistency, and flicker."""
        if len(depths) < 2:
            raise InvalidInputError("At least 2 depth frames are required for temporal evaluation.")
        if frames_rgb is not None and len(frames_rgb) != len(depths):
            raise InvalidInputError("frames_rgb length must match depths length.")

        norms = [RelativeDepthProcessor.normalize(d) for d in depths]
        f2f: list[float] = []
        motion_errs: list[float] = []

        for i in range(1, len(norms)):
            f2f.append(float(np.mean(np.abs(norms[i] - norms[i - 1]))))
            if frames_rgb is not None:
                g_prev = cv2.cvtColor(np.asarray(frames_rgb[i - 1], dtype=np.uint8), cv2.COLOR_RGB2GRAY)
                g_curr = cv2.cvtColor(np.asarray(frames_rgb[i], dtype=np.uint8), cv2.COLOR_RGB2GRAY)
                flow = cv2.calcOpticalFlowFarneback(
                    g_curr, g_prev, None, 0.5, 3, 15, 3, 5, 1.2, 0
                )
                h, w = g_curr.shape
                gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
                warped_prev = cv2.remap(
                    norms[i - 1],
                    gx + flow[:, :, 0],
                    gy + flow[:, :, 1],
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                motion_errs.append(float(np.mean(np.abs(norms[i] - warped_prev))))

        flicker = float(np.mean(np.abs(np.diff(f2f)))) if len(f2f) >= 2 else 0.0
        return TemporalMetrics(
            frame_count=len(depths),
            frame_to_frame_variation=round(float(np.mean(f2f)), 6),
            motion_aligned_consistency=round(float(np.mean(motion_errs)), 6) if motion_errs else None,
            temporal_flicker_index=round(flicker, 6),
        )
