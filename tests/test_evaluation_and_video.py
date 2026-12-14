"""Tests for depth evaluation metrics, temporal smoothing, and video streaming."""

from __future__ import annotations

import threading
from pathlib import Path

import av
import numpy as np

from depthcore.evaluation import DepthEvaluator
from depthcore.video import TemporalDepthFilter, VideoDepthProcessor


def test_depth_evaluator_exact_and_aligned() -> None:
    gt = np.linspace(1.0, 10.0, 100, dtype=np.float32).reshape(10, 10)
    exact = DepthEvaluator.evaluate(gt, gt, alignment="none")
    assert exact.abs_rel == 0.0
    assert exact.rmse == 0.0
    assert exact.delta1 == 1.0
    assert exact.spearman_rho > 0.999

    # Inverse relative prediction: pred = 1 / gt * 5 + 2
    inv_pred = (5.0 / gt) + 2.0
    aligned = DepthEvaluator.evaluate(
        inv_pred,
        gt,
        prediction_is_inverse=True,
        alignment="least_squares_disparity",
    )
    assert aligned.abs_rel < 1e-4
    assert aligned.delta1 == 1.0
    assert aligned.alignment_method == "least_squares_disparity"


def test_temporal_filter_smoothing_and_scene_reset() -> None:
    h, w = 32, 32
    frame_a = np.full((h, w, 3), 40, dtype=np.uint8)
    frame_b = np.full((h, w, 3), 230, dtype=np.uint8)  # sudden bright scene cut

    d1 = np.ones((h, w), dtype=np.float32) * 2.0
    d2 = np.ones((h, w), dtype=np.float32) * 3.0
    d_cut = np.ones((h, w), dtype=np.float32) * 10.0

    for method in ("ema", "scale_align", "optical_flow"):
        tf = TemporalDepthFilter(method=method, alpha=0.5, scene_change_threshold=0.25)
        out1, info1 = tf.apply(frame_a, d1)
        assert info1["scene_reset"] is False
        assert np.allclose(out1, d1)

        out2, info2 = tf.apply(frame_a, d2)
        assert info2["scene_reset"] is False
        assert np.all(np.isfinite(out2))

        # Scene cut must reset and NOT carry previous depth values
        out_cut, info_cut = tf.apply(frame_b, d_cut)
        assert info_cut["scene_reset"] is True
        assert np.allclose(out_cut, d_cut)


class _DummyEstimator:
    """Fast deterministic estimator for streaming video pipeline unit tests."""

    class _Spec:
        model_id = "dummy-test-model"

    spec = _Spec()
    device = "cpu"

    def predict(self, image: np.ndarray, resolution=None):  # noqa: ANN001, ANN201
        from depthcore.estimator import DepthResult

        h, w = image.shape[:2]
        mean_val = float(np.mean(image)) / 255.0 + 1.0
        depth = np.full((h, w), mean_val, dtype=np.float32)
        return DepthResult(
            image=image,
            depth=depth,
            normalized_depth=np.zeros((h, w), dtype=np.float32),
            valid_mask=np.ones((h, w), dtype=bool),
            depth_type="relative_inverse",
            direction_convention="higher_is_closer",
            unit="relative",
            is_metric=False,
            model_id="dummy-test-model",
            device="cpu",
            precision="fp32",
            inference_time_ms=1.0,
            input_resolution=(h, w),
        )


def _create_test_video(path: Path, n_frames: int = 8, width: int = 64, height: int = 48) -> None:
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=12)
        ctx = getattr(stream, "cctx", stream)
        ctx.width = width
        ctx.height = height
        ctx.pix_fmt = "yuv420p"
        for i in range(n_frames):
            rgb = np.zeros((height, width, 3), dtype=np.uint8)
            rgb[:, :, 0] = (i * 25) % 255
            rgb[:, (i * 4) % (width - 10) : (i * 4) % (width - 10) + 10, 1] = 220
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def test_video_streaming_export_and_cancellation(tmp_path: Path) -> None:
    vid_path = tmp_path / "sample.mp4"
    _create_test_video(vid_path, n_frames=8)

    proc = VideoDepthProcessor(
        estimator=_DummyEstimator(),  # type: ignore[arg-type]
        temporal_filter=TemporalDepthFilter(method="scale_align", alpha=0.6),
    )
    probe = proc.probe_video(vid_path)
    assert probe["width"] == 64 and probe["height"] == 48

    out_vid = tmp_path / "out_depth.mp4"
    depth_dir = tmp_path / "depths"
    summary = proc.process(
        video_path=vid_path,
        output_video_path=out_vid,
        output_depth_dir=depth_dir,
        sample_stride=2,
        side_by_side=True,
    )
    assert summary.frames_processed == 4
    assert summary.cancelled is False
    assert out_vid.exists() and out_vid.stat().st_size > 0
    assert len(list(depth_dir.glob("*.npy"))) == 4

    # Test clean cancellation
    cancel = threading.Event()
    cancel.set()
    summary_cancel = proc.process(video_path=vid_path, cancel_event=cancel)
    assert summary_cancel.cancelled is True
    assert summary_cancel.frames_processed == 0


def test_temporal_metrics_evaluation() -> None:
    frames = [np.full((32, 32, 3), 50 + i * 5, dtype=np.uint8) for i in range(4)]
    depths = [np.linspace(1.0, 2.0 + 0.1 * i, 32 * 32, dtype=np.float32).reshape(32, 32) for i in range(4)]
    tm = DepthEvaluator.evaluate_temporal_sequence(depths, frames_rgb=frames)
    assert tm.frame_count == 4
    assert tm.frame_to_frame_variation >= 0.0
    assert tm.motion_aligned_consistency is not None
