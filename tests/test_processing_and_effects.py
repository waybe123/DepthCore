"""Tests for relative/metric depth processing, refinement, and depth-based effects."""

from __future__ import annotations

import numpy as np
import pytest

from depthcore.effects import DepthEffects
from depthcore.processing import DepthRefiner, MetricDepthProcessor, RelativeDepthProcessor


def test_relative_depth_normalization_and_inversion() -> None:
    disp = np.array([[1.0, 2.0], [4.0, np.nan]], dtype=np.float32)
    cleaned, mask = RelativeDepthProcessor.mask_invalid(disp, min_valid=0.1)
    assert mask[1, 1] == False  # noqa: E712
    assert cleaned[1, 1] == 0.0

    norm = RelativeDepthProcessor.normalize(disp, valid_mask=mask, percentile_range=(0.0, 100.0))
    assert pytest.approx(norm[0, 0], abs=1e-5) == 0.0
    assert pytest.approx(norm[1, 0], abs=1e-5) == 1.0
    assert norm[1, 1] == 0.0

    rel_d = RelativeDepthProcessor.inverse_to_relative_depth(disp)
    assert pytest.approx(rel_d[0, 0], rel=1e-5) == 1.0
    assert pytest.approx(rel_d[1, 0], rel=1e-5) == 0.25


def test_scale_and_shift_alignment_and_metric_clipping() -> None:
    gt = np.linspace(1.0, 10.0, 100, dtype=np.float32).reshape(10, 10)
    pred = (gt - 0.5) / 2.0  # gt = 2.0 * pred + 0.5
    aligned, scale, shift = RelativeDepthProcessor.align_scale_and_shift(pred, gt, method="least_squares")
    assert pytest.approx(scale, rel=1e-3) == 2.0
    assert pytest.approx(shift, abs=1e-2) == 0.5
    assert np.allclose(aligned, gt, atol=1e-3)

    metric, valid = MetricDepthProcessor.validate_and_clip(
        np.array([[0.01, 2.5], [25.0, np.inf]], dtype=np.float32),
        min_depth_m=0.1,
        max_depth_m=20.0,
    )
    assert valid.tolist() == [[False, True], [False, False]]
    assert metric[0, 1] == 2.5


def test_depth_refinement_methods() -> None:
    h, w = 48, 48
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :24] = [200, 30, 30]
    img[:, 24:] = [30, 30, 200]

    depth = np.ones((h, w), dtype=np.float32) * 5.0
    depth[:, :24] = 1.5
    depth[10, 10] = np.nan
    depth[20, 30] = 50.0  # impulse spike

    filled = DepthRefiner.interpolate_invalid(depth, method="nearest")
    assert np.all(np.isfinite(filled))
    assert pytest.approx(filled[10, 10], abs=1e-5) == 1.5

    med = DepthRefiner.median_filter(filled, kernel_size=3)
    assert med[20, 30] < 10.0  # impulse removed

    bilat = DepthRefiner.bilateral_filter(filled)
    assert bilat.shape == depth.shape

    edge_aware = DepthRefiner.refine(depth, image=img, method="edge_aware", strength=0.6)
    assert np.all(np.isfinite(edge_aware))
    # Left and right halves remain clearly separated across the RGB edge
    assert float(np.mean(edge_aware[:, :20])) < 2.2
    assert float(np.mean(edge_aware[:, 28:])) > 4.3


def test_depth_effects_outputs() -> None:
    h, w = 40, 40
    rng = np.random.default_rng(1)
    img = rng.integers(20, 230, size=(h, w, 3), dtype=np.uint8)
    # higher_is_closer: top half close (10.0), bottom half far (1.0)
    depth = np.ones((h, w), dtype=np.float32)
    depth[:20, :] = 10.0
    depth[20:, :] = 1.0

    blur = DepthEffects.background_blur(img, depth, focal_depth=0.0, focal_range=0.1, blur_strength=15.0)
    assert blur.shape == img.shape and blur.dtype == np.uint8

    fg, mask = DepthEffects.foreground_separation(img, depth, threshold=0.5)
    assert fg.shape == img.shape
    assert bool(np.all(mask[:20, :]))
    assert bool(not np.any(mask[20:, :]))

    fog = DepthEffects.depth_fog(img, depth, density=0.8)
    assert fog.shape == img.shape
    cmap = DepthEffects.color_map(depth, colormap="inferno")
    assert cmap.shape == (h, w, 3)
