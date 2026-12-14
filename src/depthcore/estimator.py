"""Neural monocular depth estimation engine (`DepthEstimator` & `DepthResult`)."""

from __future__ import annotations

import contextlib
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from depthcore.config import SecurityConfig
from depthcore.exceptions import HardwareResourceError, InvalidInputError
from depthcore.hardware import (
    MemoryTracker,
    clear_memory_cache,
    detect_hardware,
    resolve_precision,
    select_device,
    suggest_safe_settings,
)
from depthcore.io_image import (
    ImageInput,
    LoadedImage,
    compute_aspect_preserving_size,
    load_image,
)
from depthcore.logging_utils import get_logger
from depthcore.models import ModelSpec, get_model_spec, load_hf_depth_model
from depthcore.processing import MetricDepthProcessor, RelativeDepthProcessor

_LOGGER = get_logger("depthcore.estimator")


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


@dataclass
class DepthResult:
    """Output container for monocular depth estimation."""

    image: np.ndarray  # (H, W, 3) uint8 RGB
    depth: np.ndarray  # (H, W) float32 raw predicted depth at original resolution
    normalized_depth: np.ndarray  # (H, W) float32 in [0, 1] for visualization
    valid_mask: np.ndarray  # (H, W) bool
    depth_type: str  # "relative_inverse" | "metric_meters" | "calibrated_metric_meters"
    direction_convention: str  # "higher_is_closer" | "higher_is_farther"
    unit: str  # "relative" | "meters"
    is_metric: bool
    model_id: str
    device: str
    precision: str
    inference_time_ms: float
    input_resolution: tuple[int, int]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.depth.shape[0]), int(self.depth.shape[1]))

    def save_depth(self, path: str | Path) -> Path:
        """Save the depth map to ``.npy``, ``.npz``, ``.png`` (16-bit), or ``.tiff``."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        ext = out.suffix.lower()

        if ext == ".npy":
            np.save(out, self.depth.astype(np.float32))
            return out
        if ext == ".npz":
            np.savez_compressed(
                out,
                depth=self.depth.astype(np.float32),
                normalized_depth=self.normalized_depth.astype(np.float32),
                valid_mask=self.valid_mask.astype(bool),
                is_metric=np.array(self.is_metric),
                unit=np.array(self.unit),
                depth_type=np.array(self.depth_type),
                direction_convention=np.array(self.direction_convention),
                model_id=np.array(self.model_id),
            )
            return out
        if ext == ".png":
            if self.is_metric:
                # Millimeter encoding (1 unit = 1 mm, up to 65.535 m)
                mm = np.clip(np.round(self.depth * 1000.0), 0, 65535).astype(np.uint16)
                Image.fromarray(mm).save(out)
            else:
                scaled = np.clip(np.round(self.normalized_depth * 65535.0), 0, 65535).astype(np.uint16)
                Image.fromarray(scaled).save(out)
            return out
        if ext in (".tif", ".tiff"):
            Image.fromarray(self.depth.astype(np.float32), mode="F").save(out)
            return out
        raise InvalidInputError(
            f"Unsupported depth output extension {ext!r}. Use .npy, .npz, .png, or .tiff."
        )

    def save_visualization(
        self,
        path: str | Path,
        colormap: str = "inferno",
        invert: bool = False,
    ) -> Path:
        """Save a colorized RGB depth visualization image."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        vis = RelativeDepthProcessor.colorize(
            self.depth,
            colormap=colormap,
            valid_mask=self.valid_mask,
            invert=invert,
        )
        Image.fromarray(vis, mode="RGB").save(out)
        return out

    def to_metric(self, scale: float, shift: float = 0.0) -> DepthResult:
        """Convert relative depth into calibrated metric meters using external scale/shift."""
        if scale <= 0.0:
            raise InvalidInputError(f"Calibration scale must be positive, got {scale}.")
        if self.direction_convention == "higher_is_closer":
            base = RelativeDepthProcessor.inverse_to_relative_depth(self.depth)
        else:
            base = self.depth
        metric = (base.astype(np.float64) * float(scale) + float(shift)).astype(np.float32)
        cleaned, mask = MetricDepthProcessor.validate_and_clip(metric, min_depth_m=0.01, max_depth_m=500.0)
        norm = RelativeDepthProcessor.normalize(cleaned, valid_mask=mask)
        meta = dict(self.metadata)
        meta["calibrated_scale"] = float(scale)
        meta["calibrated_shift"] = float(shift)
        return DepthResult(
            image=self.image,
            depth=cleaned,
            normalized_depth=norm,
            valid_mask=mask,
            depth_type="calibrated_metric_meters",
            direction_convention="higher_is_farther",
            unit="meters",
            is_metric=True,
            model_id=self.model_id,
            device=self.device,
            precision=self.precision,
            inference_time_ms=self.inference_time_ms,
            input_resolution=self.input_resolution,
            metadata=meta,
        )


class DepthEstimator:
    """Hardware-aware monocular neural depth estimator.

    Supports single-image and batched inference on CPU or CUDA with configurable
    input resolution, mixed precision, safe model loading, and controlled OOM fallback.
    """

    def __init__(
        self,
        model: str = "depth-anything-v2-small",
        device: str = "auto",
        precision: str = "auto",
        resolution: int | tuple[int, int] | None = None,
        fallback_to_cpu: bool = True,
        local_files_only: bool = False,
        security: SecurityConfig | None = None,
        auto_load: bool = True,
    ) -> None:
        self.spec: ModelSpec = get_model_spec(model)
        self.security = security or SecurityConfig()
        self.security.validate()
        self.fallback_to_cpu = bool(fallback_to_cpu)
        self.local_files_only = bool(local_files_only)
        self.requested_resolution = resolution

        self.device: torch.device = select_device(device, fallback_to_cpu=self.fallback_to_cpu)
        self.precision: str = resolve_precision(precision, self.device)
        self.hardware_profile = detect_hardware()

        self._processor: Any = None
        self._model: Any = None
        self.load_time_ms: float = 0.0

        if auto_load:
            self.load()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._processor is not None

    def load(self) -> None:
        """Load the pretrained weights onto the selected target device."""
        if self.is_loaded:
            return
        t0 = time.perf_counter()
        processor, model = load_hf_depth_model(
            self.spec,
            security=self.security,
            local_files_only=self.local_files_only,
        )
        try:
            model = model.to(self.device)
        except Exception as exc:
            if _is_oom_error(exc) and self.fallback_to_cpu and self.device.type == "cuda":
                _LOGGER.warning("CUDA OOM during model load; falling back to CPU.")
                clear_memory_cache()
                self.device = torch.device("cpu")
                self.precision = "fp32"
                model = model.to(self.device)
            else:
                raise HardwareResourceError(f"Unable to move model to {self.device}: {exc}") from exc

        self._processor = processor
        self._model = model
        self.load_time_ms = (time.perf_counter() - t0) * 1000.0
        _LOGGER.info(
            "Loaded %s on %s (%s) in %.1f ms",
            self.spec.model_id,
            self.device,
            self.precision,
            self.load_time_ms,
        )

    def unload(self) -> None:
        """Unload model weights from GPU/CPU memory and clear caches."""
        if self._model is not None:
            with contextlib.suppress(Exception):
                self._model.to("cpu")
        self._model = None
        self._processor = None
        clear_memory_cache()
        _LOGGER.info("Unloaded model %s.", self.spec.model_id)

    def __enter__(self) -> DepthEstimator:
        self.load()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.unload()

    def _resolve_target_hw(self, orig_h: int, orig_w: int, resolution: int | tuple[int, int] | None) -> tuple[int, int]:
        res = resolution if resolution is not None else self.requested_resolution
        if res is None:
            res = self.spec.default_input_resolution[0]
        fixed_square = "swinv2" in self.spec.architecture.lower()
        if fixed_square:
            # SwinV2-256 positional embeddings expect 256x256
            return self.spec.default_input_resolution
        return compute_aspect_preserving_size(
            orig_height=orig_h,
            orig_width=orig_w,
            target_resolution=res,
            patch_multiple=self.spec.patch_multiple,
            fixed_square=False,
        )

    def _prepare_batch_tensors(
        self,
        loaded_images: list[LoadedImage],
        target_hw: tuple[int, int],
    ) -> dict[str, torch.Tensor]:
        th, tw = target_hw
        resized_imgs = []
        for item in loaded_images:
            if (item.height, item.width) != (th, tw):
                interp = cv2.INTER_AREA if (th < item.height or tw < item.width) else cv2.INTER_CUBIC
                arr = cv2.resize(item.rgb, (tw, th), interpolation=interp)
            else:
                arr = item.rgb
            resized_imgs.append(Image.fromarray(arr, mode="RGB"))

        inputs = self._processor(
            images=resized_imgs,
            return_tensors="pt",
            do_resize=False,
        )
        return {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

    def _forward_batch(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        amp_dtype = None
        if self.device.type == "cuda":
            if self.precision == "fp16":
                amp_dtype = torch.float16
            elif self.precision == "bf16":
                amp_dtype = torch.bfloat16

        with torch.inference_mode():
            if amp_dtype is not None:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    outputs = self._model(**inputs)
            else:
                outputs = self._model(**inputs)
        return outputs.predicted_depth.detach().float()

    def _build_result(
        self,
        loaded: LoadedImage,
        raw_depth_tensor: torch.Tensor,
        target_hw: tuple[int, int],
        elapsed_ms: float,
        peak_ram_mb: float,
        peak_vram_mb: float,
    ) -> DepthResult:
        interp = F.interpolate(
            raw_depth_tensor.unsqueeze(0).unsqueeze(0),
            size=(loaded.height, loaded.width),
            mode="bicubic",
            align_corners=False,
        ).squeeze(0).squeeze(0)
        depth_np = interp.cpu().numpy().astype(np.float32)

        if self.spec.is_metric:
            max_m = self.spec.max_depth_meters or 80.0
            depth_np, valid_mask = MetricDepthProcessor.validate_and_clip(
                depth_np, min_depth_m=0.01, max_depth_m=max_m
            )
            unit = "meters"
        else:
            depth_np, valid_mask = RelativeDepthProcessor.mask_invalid(depth_np)
            unit = "relative"

        norm = RelativeDepthProcessor.normalize(depth_np, valid_mask=valid_mask)
        return DepthResult(
            image=loaded.rgb,
            depth=depth_np,
            normalized_depth=norm,
            valid_mask=valid_mask,
            depth_type=self.spec.depth_type,
            direction_convention=self.spec.direction_convention,
            unit=unit,
            is_metric=self.spec.is_metric,
            model_id=self.spec.model_id,
            device=str(self.device),
            precision=self.precision,
            inference_time_ms=round(elapsed_ms, 3),
            input_resolution=target_hw,
            metadata={
                "source": loaded.source,
                "original_size": [loaded.width, loaded.height],
                "exif_transposed": loaded.exif_transposed,
                "peak_ram_mb": peak_ram_mb,
                "peak_vram_mb": peak_vram_mb,
            },
        )

    def predict(
        self,
        image: ImageInput,
        resolution: int | tuple[int, int] | None = None,
    ) -> DepthResult:
        """Estimate depth for a single RGB image."""
        results = self.predict_batch([image], batch_size=1, resolution=resolution)
        return results[0]

    def predict_batch(
        self,
        images: Sequence[ImageInput],
        batch_size: int = 1,
        resolution: int | tuple[int, int] | None = None,
    ) -> list[DepthResult]:
        """Estimate depth across a sequence of images with controlled OOM handling."""
        if not images:
            return []
        if batch_size < 1:
            raise InvalidInputError(f"batch_size must be >= 1, got {batch_size}.")
        if not self.is_loaded:
            self.load()

        loaded_items = [load_image(img, security=self.security) for img in images]
        all_results: list[DepthResult] = []

        # Group into chunks of batch_size; resize each chunk to the first item's target_hw
        for start in range(0, len(loaded_items), batch_size):
            chunk = loaded_items[start : start + batch_size]
            target_hw = self._resolve_target_hw(chunk[0].height, chunk[0].width, resolution)

            try:
                with MemoryTracker(self.device) as tracker:
                    tensors = self._prepare_batch_tensors(chunk, target_hw)
                    preds = self._forward_batch(tensors)
            except Exception as exc:
                if _is_oom_error(exc):
                    clear_memory_cache()
                    advice = suggest_safe_settings(
                        detect_hardware(),
                        requested_resolution=max(target_hw),
                        requested_batch_size=batch_size,
                    )
                    if self.fallback_to_cpu and self.device.type == "cuda":
                        _LOGGER.warning(
                            "CUDA out of memory at resolution=%s, batch_size=%d. Falling back to CPU (%s).",
                            target_hw,
                            batch_size,
                            advice.get("warning") or "switch to CPU",
                        )
                        self.device = torch.device("cpu")
                        self.precision = "fp32"
                        self._model = self._model.to(self.device)
                        with MemoryTracker(self.device) as tracker:
                            tensors = self._prepare_batch_tensors(chunk, target_hw)
                            preds = self._forward_batch(tensors)
                    else:
                        raise HardwareResourceError(
                            f"Out of memory during inference (resolution={target_hw}, batch_size={batch_size}). "
                            f"Suggested settings: resolution<={advice['resolution']}, batch_size=1."
                        ) from exc
                else:
                    raise

            per_item_ms = tracker.elapsed_ms / max(len(chunk), 1)
            for idx, item in enumerate(chunk):
                all_results.append(
                    self._build_result(
                        loaded=item,
                        raw_depth_tensor=preds[idx],
                        target_hw=target_hw,
                        elapsed_ms=per_item_ms,
                        peak_ram_mb=tracker.peak_ram_mb,
                        peak_vram_mb=tracker.peak_vram_mb,
                    )
                )

        return all_results
