"""Streaming video depth estimation and temporal consistency filtering."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np

from depthcore.estimator import DepthEstimator
from depthcore.exceptions import InvalidInputError, VideoProcessingError
from depthcore.logging_utils import get_logger
from depthcore.processing import RelativeDepthProcessor

_LOGGER = get_logger("depthcore.video")

SUPPORTED_VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mov", ".avi", ".mkv"})


@dataclass
class TemporalState:
    """Bounded two-frame state for temporal depth smoothing."""

    prev_gray: np.ndarray | None = None
    prev_depth: np.ndarray | None = None
    scene_resets: int = 0
    frames_processed: int = 0


class TemporalDepthFilter:
    """Post-hoc temporal filtering for frame-by-frame monocular depth predictions.

    Note: Temporal filtering reduces frame-to-frame flicker via smoothing and
    motion compensation, but is not a video-trained depth model and may introduce
    motion lag or ghosting around fast-moving occlusions.
    """

    def __init__(
        self,
        method: str = "scale_align",
        alpha: float = 0.6,
        scene_change_threshold: float = 0.28,
    ) -> None:
        if method not in ("none", "ema", "scale_align", "optical_flow"):
            raise InvalidInputError(
                f"Unknown temporal method {method!r}. Expected 'none', 'ema', 'scale_align', or 'optical_flow'."
            )
        if not (0.0 < alpha <= 1.0):
            raise InvalidInputError(f"alpha must be in (0, 1], got {alpha}.")
        if not (0.0 < scene_change_threshold <= 1.0):
            raise InvalidInputError(
                f"scene_change_threshold must be in (0, 1], got {scene_change_threshold}."
            )
        self.method = method
        self.alpha = float(alpha)
        self.scene_change_threshold = float(scene_change_threshold)
        self.state = TemporalState()

    def reset(self) -> None:
        self.state.prev_gray = None
        self.state.prev_depth = None

    def _detect_scene_change(self, prev_gray: np.ndarray, curr_gray: np.ndarray) -> tuple[bool, float]:
        # Normalized L1 intensity difference + histogram Bhattacharyya distance
        l1_diff = float(np.mean(np.abs(curr_gray.astype(np.float32) - prev_gray.astype(np.float32))) / 255.0)
        h1 = cv2.calcHist([prev_gray], [0], None, [32], [0, 256])
        h2 = cv2.calcHist([curr_gray], [0], None, [32], [0, 256])
        cv2.normalize(h1, h1)
        cv2.normalize(h2, h2)
        bhat = float(cv2.compareHist(h1, h2, cv2.HISTCMP_BHATTACHARYYA))
        score = 0.5 * l1_diff + 0.5 * bhat
        return score >= self.scene_change_threshold, score

    @staticmethod
    def _warp_depth_with_flow(
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
        prev_depth: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        # Compute backward optical flow from curr -> prev so we can sample prev_depth at curr pixels
        flow = cv2.calcOpticalFlowFarneback(
            curr_gray,
            prev_gray,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )
        h, w = curr_gray.shape
        grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        map_x = grid_x + flow[:, :, 0]
        map_y = grid_y + flow[:, :, 1]

        warped_depth = cv2.remap(
            prev_depth.astype(np.float32),
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        warped_gray = cv2.remap(
            prev_gray.astype(np.float32),
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        # Photometric consistency mask to suppress ghosting on occlusions/fast motion
        photo_err = np.abs(warped_gray - curr_gray.astype(np.float32)) / 255.0
        confidence = np.clip(1.0 - photo_err * 3.5, 0.0, 1.0).astype(np.float32)
        return warped_depth, confidence

    def apply(self, frame_rgb: np.ndarray, depth: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """Filter a frame's depth map using bounded temporal history."""
        curr_gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
        curr_depth = np.asarray(depth, dtype=np.float32)
        self.state.frames_processed += 1

        info: dict[str, Any] = {
            "scene_reset": False,
            "scene_score": 0.0,
            "method": self.method,
        }

        if self.method == "none" or self.state.prev_depth is None or self.state.prev_gray is None:
            self.state.prev_gray = curr_gray
            self.state.prev_depth = curr_depth.copy()
            return curr_depth.copy(), info

        is_cut, scene_score = self._detect_scene_change(self.state.prev_gray, curr_gray)
        info["scene_score"] = round(scene_score, 4)
        if is_cut:
            self.state.scene_resets += 1
            info["scene_reset"] = True
            self.state.prev_gray = curr_gray
            self.state.prev_depth = curr_depth.copy()
            return curr_depth.copy(), info

        prev_d = self.state.prev_depth

        if self.method == "ema":
            filtered = self.alpha * curr_depth + (1.0 - self.alpha) * prev_d
        elif self.method == "scale_align":
            # Robust median/MAD affine alignment of prev_d toward curr_depth scale before EMA
            valid = np.isfinite(curr_depth) & np.isfinite(prev_d)
            if np.sum(valid) > 16:
                med_c = float(np.median(curr_depth[valid]))
                med_p = float(np.median(prev_d[valid]))
                mad_c = float(np.median(np.abs(curr_depth[valid] - med_c)))
                mad_p = float(np.median(np.abs(prev_d[valid] - med_p)))
                scale = (mad_c / mad_p) if mad_p > 1e-6 else 1.0
                scale = float(np.clip(scale, 0.5, 2.0))
                aligned_prev = (prev_d - med_p) * scale + med_c
            else:
                aligned_prev = prev_d
            filtered = self.alpha * curr_depth + (1.0 - self.alpha) * aligned_prev
        elif self.method == "optical_flow":
            warped_prev, conf = self._warp_depth_with_flow(self.state.prev_gray, curr_gray, prev_d)
            # Effective previous weight scales with photometric confidence
            w_curr = np.clip(self.alpha + (1.0 - self.alpha) * (1.0 - conf), self.alpha, 1.0)
            filtered = w_curr * curr_depth + (1.0 - w_curr) * warped_prev
        else:
            filtered = curr_depth

        filtered = filtered.astype(np.float32)
        self.state.prev_gray = curr_gray
        self.state.prev_depth = filtered.copy()
        return filtered, info


@dataclass
class VideoDepthSummary:
    """Summary metrics from streaming video depth processing."""

    input_path: str
    output_video_path: str | None
    output_depth_dir: str | None
    model_id: str
    device: str
    temporal_method: str
    frames_decoded: int
    frames_processed: int
    scene_resets: int
    cancelled: bool
    source_fps: float
    processing_fps: float
    total_time_s: float
    mean_frame_latency_ms: float
    frame_to_frame_variation: float
    temporal_flicker_index: float
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class VideoDepthProcessor:
    """Sequential streaming video depth estimation and visualization pipeline.

    Decodes video frames lazily one-by-one via PyAV without loading the entire
    video into RAM. Supports incremental depth map export, colorized video output,
    temporal consistency filtering, progress callbacks, and cancellation.
    """

    def __init__(
        self,
        estimator: DepthEstimator,
        temporal_filter: TemporalDepthFilter | None = None,
    ) -> None:
        self.estimator = estimator
        self.temporal_filter = temporal_filter or TemporalDepthFilter(method="scale_align")

    @staticmethod
    def probe_video(video_path: str | Path) -> dict[str, Any]:
        """Inspect container and stream metadata without decoding all frames."""
        path = Path(video_path)
        if not path.exists() or not path.is_file():
            raise InvalidInputError(f"Video file does not exist: {path}")
        if path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
            raise InvalidInputError(
                f"Unsupported video extension {path.suffix!r}. Supported: {sorted(SUPPORTED_VIDEO_EXTENSIONS)}"
            )
        try:
            with av.open(str(path)) as container:
                if not container.streams.video:
                    raise VideoProcessingError(f"No video stream found in {path}")
                stream = container.streams.video[0]
                ctx = getattr(stream, "cctx", stream)
                fps = float(stream.average_rate) if stream.average_rate else 30.0
                return {
                    "path": str(path),
                    "width": int(ctx.width),
                    "height": int(ctx.height),
                    "fps": round(fps, 3),
                    "frames": int(stream.frames or 0),
                    "codec": stream.codec_context.name,
                    "duration_s": round(float(container.duration / 1_000_000), 3)
                    if container.duration
                    else None,
                }
        except VideoProcessingError:
            raise
        except Exception as exc:
            raise VideoProcessingError(f"Failed to probe video {path}: {exc}") from exc

    def process(
        self,
        video_path: str | Path,
        output_video_path: str | Path | None = None,
        output_depth_dir: str | Path | None = None,
        sample_stride: int = 1,
        max_frames: int | None = None,
        start_frame: int = 0,
        resolution: int | tuple[int, int] | None = None,
        colormap: str = "inferno",
        side_by_side: bool = True,
        progress_callback: Callable[[int, int | None, dict[str, Any]], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> VideoDepthSummary:
        """Process a video stream sequentially and export depth outputs."""
        if sample_stride < 1:
            raise InvalidInputError(f"sample_stride must be >= 1, got {sample_stride}.")
        if start_frame < 0:
            raise InvalidInputError(f"start_frame must be >= 0, got {start_frame}.")

        meta = self.probe_video(video_path)
        src_path = Path(video_path)
        self.temporal_filter.reset()
        self.temporal_filter.state.scene_resets = 0
        self.temporal_filter.state.frames_processed = 0

        depth_dir_path: Path | None = None
        if output_depth_dir is not None:
            depth_dir_path = Path(output_depth_dir)
            depth_dir_path.mkdir(parents=True, exist_ok=True)

        out_container: Any = None
        out_stream: Any = None
        out_vid_str: str | None = None
        if output_video_path is not None:
            out_vid_path = Path(output_video_path)
            out_vid_path.parent.mkdir(parents=True, exist_ok=True)
            out_vid_str = str(out_vid_path)

        t_start = time.perf_counter()
        decoded_count = 0
        processed_count = 0
        cancelled = False
        latencies_ms: list[float] = []
        f2f_diffs: list[float] = []
        prev_norm_depth: np.ndarray | None = None
        prev_diff: float | None = None
        flicker_deltas: list[float] = []

        try:
            with av.open(str(src_path)) as in_container:
                in_stream = in_container.streams.video[0]
                in_ctx = getattr(in_stream, "cctx", in_stream)
                in_ctx.thread_type = "AUTO"
                src_fps = float(in_stream.average_rate) if in_stream.average_rate else 24.0
                total_est = int(in_stream.frames) if in_stream.frames else None
                out_fps = max(1, int(round(src_fps / sample_stride)))

                for frame in in_container.decode(in_stream):
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled = True
                        break

                    idx = decoded_count
                    decoded_count += 1
                    if idx < start_frame:
                        continue
                    if (idx - start_frame) % sample_stride != 0:
                        continue
                    if max_frames is not None and processed_count >= max_frames:
                        break

                    frame_rgb = frame.to_ndarray(format="rgb24")
                    t_f0 = time.perf_counter()
                    result = self.estimator.predict(frame_rgb, resolution=resolution)
                    filtered_depth, t_info = self.temporal_filter.apply(frame_rgb, result.depth)
                    frame_ms = (time.perf_counter() - t_f0) * 1000.0
                    latencies_ms.append(frame_ms)

                    norm = RelativeDepthProcessor.normalize(filtered_depth, valid_mask=result.valid_mask)
                    if prev_norm_depth is not None and not t_info["scene_reset"]:
                        diff = float(np.mean(np.abs(norm - prev_norm_depth)))
                        f2f_diffs.append(diff)
                        if prev_diff is not None:
                            flicker_deltas.append(abs(diff - prev_diff))
                        prev_diff = diff
                    elif t_info["scene_reset"]:
                        prev_diff = None
                    prev_norm_depth = norm

                    if depth_dir_path is not None:
                        np.save(depth_dir_path / f"depth_{processed_count:06d}.npy", filtered_depth)

                    if out_vid_str is not None:
                        vis_rgb = RelativeDepthProcessor.colorize(
                            filtered_depth,
                            colormap=colormap,
                            valid_mask=result.valid_mask,
                        )
                        out_rgb = (
                            np.hstack([frame_rgb, vis_rgb]) if side_by_side else vis_rgb
                        )
                        if out_container is None:
                            out_container = av.open(out_vid_str, mode="w")
                            out_stream = out_container.add_stream("mpeg4", rate=out_fps)
                            out_ctx = getattr(out_stream, "cctx", out_stream)
                            out_ctx.width = int(out_rgb.shape[1])
                            out_ctx.height = int(out_rgb.shape[0])
                            out_ctx.pix_fmt = "yuv420p"
                        av_frame = av.VideoFrame.from_ndarray(out_rgb, format="rgb24")
                        for packet in out_stream.encode(av_frame):
                            out_container.mux(packet)

                    processed_count += 1
                    if progress_callback is not None:
                        progress_callback(processed_count, total_est, t_info)

                if out_container is not None and out_stream is not None:
                    for packet in out_stream.encode():
                        out_container.mux(packet)
        except Exception as exc:
            raise VideoProcessingError(f"Video processing failed on {src_path}: {exc}") from exc
        finally:
            if out_container is not None:
                out_container.close()

        total_s = max(time.perf_counter() - t_start, 1e-6)
        warnings = []
        if self.temporal_filter.method != "none":
            warnings.append(
                f"Temporal filtering ({self.temporal_filter.method}) reduces flicker but is not a "
                "video-trained depth model and may introduce motion lag or ghosting."
            )

        return VideoDepthSummary(
            input_path=str(src_path),
            output_video_path=out_vid_str,
            output_depth_dir=str(depth_dir_path) if depth_dir_path is not None else None,
            model_id=self.estimator.spec.model_id,
            device=str(self.estimator.device),
            temporal_method=self.temporal_filter.method,
            frames_decoded=decoded_count,
            frames_processed=processed_count,
            scene_resets=self.temporal_filter.state.scene_resets,
            cancelled=cancelled,
            source_fps=float(meta["fps"]),
            processing_fps=round(processed_count / total_s, 3),
            total_time_s=round(total_s, 3),
            mean_frame_latency_ms=round(float(np.mean(latencies_ms)) if latencies_ms else 0.0, 3),
            frame_to_frame_variation=round(float(np.mean(f2f_diffs)) if f2f_diffs else 0.0, 6),
            temporal_flicker_index=round(float(np.mean(flicker_deltas)) if flicker_deltas else 0.0, 6),
            warnings=warnings,
        )
