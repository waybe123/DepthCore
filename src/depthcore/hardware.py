"""Hardware detection, device selection, and memory tracking."""

from __future__ import annotations

import gc
import os
import platform
import time
from dataclasses import asdict, dataclass
from typing import Any

import psutil
import torch

from depthcore.exceptions import HardwareResourceError
from depthcore.logging_utils import get_logger

_LOGGER = get_logger("depthcore.hardware")


@dataclass(frozen=True)
class HardwareProfile:
    """Snapshot of available CPU, RAM, and CUDA GPU resources."""

    os_name: str
    os_release: str
    architecture: str
    python_version: str
    cpu_name: str
    cpu_physical_cores: int
    cpu_logical_cores: int
    ram_total_gb: float
    ram_available_gb: float
    torch_version: str
    cuda_available: bool
    gpu_count: int
    gpu_name: str | None
    vram_total_gb: float | None
    vram_free_gb: float | None
    fp16_supported: bool
    bf16_supported: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_hardware() -> HardwareProfile:
    """Inspect CPU, system RAM, PyTorch runtime, and CUDA GPU availability."""
    vm = psutil.virtual_memory()
    cuda_available = bool(torch.cuda.is_available())
    gpu_count = int(torch.cuda.device_count()) if cuda_available else 0
    gpu_name: str | None = None
    vram_total_gb: float | None = None
    vram_free_gb: float | None = None
    fp16_supported = False
    bf16_supported = False

    if cuda_available and gpu_count > 0:
        props = torch.cuda.get_device_properties(0)
        gpu_name = str(props.name)
        vram_total_gb = round(props.total_memory / (1024**3), 3)
        try:
            free_bytes, _ = torch.cuda.mem_get_info(0)
            vram_free_gb = round(free_bytes / (1024**3), 3)
        except RuntimeError:
            vram_free_gb = vram_total_gb
        fp16_supported = props.major >= 7
        bf16_supported = bool(torch.cuda.is_bf16_supported())

    return HardwareProfile(
        os_name=platform.system(),
        os_release=platform.release(),
        architecture=platform.machine(),
        python_version=platform.python_version(),
        cpu_name=platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "unknown"),
        cpu_physical_cores=psutil.cpu_count(logical=False) or 1,
        cpu_logical_cores=psutil.cpu_count(logical=True) or 1,
        ram_total_gb=round(vm.total / (1024**3), 3),
        ram_available_gb=round(vm.available / (1024**3), 3),
        torch_version=str(torch.__version__),
        cuda_available=cuda_available,
        gpu_count=gpu_count,
        gpu_name=gpu_name,
        vram_total_gb=vram_total_gb,
        vram_free_gb=vram_free_gb,
        fp16_supported=fp16_supported,
        bf16_supported=bf16_supported,
    )


def select_device(requested: str = "auto", fallback_to_cpu: bool = True) -> torch.device:
    """Resolve ``auto``, ``cpu``, or ``cuda`` into a valid :class:`torch.device`."""
    req = requested.strip().lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        _LOGGER.info("CUDA unavailable; selecting CPU execution.")
        return torch.device("cpu")

    if req == "cpu":
        return torch.device("cpu")

    if req == "cuda" or req.startswith("cuda:"):
        if torch.cuda.is_available():
            return torch.device(req if ":" in req else "cuda:0")
        if fallback_to_cpu:
            _LOGGER.warning("Requested %r but CUDA is unavailable; falling back to CPU.", requested)
            return torch.device("cpu")
        raise HardwareResourceError(f"Requested device {requested!r} but CUDA is not available.")

    raise ValueError(f"Unsupported device specification: {requested!r}")


def resolve_precision(precision: str, device: torch.device) -> str:
    """Resolve ``auto``, ``fp32``, ``fp16``, or ``bf16`` for the target device."""
    prec = precision.strip().lower()
    if device.type == "cpu":
        if prec in ("fp16",):
            _LOGGER.warning("fp16 autocast on CPU is unsupported/slow; using fp32.")
            return "fp32"
        if prec == "auto":
            return "fp32"
        if prec in ("fp32", "bf16"):
            return prec
        raise ValueError(f"Unsupported precision: {precision!r}")

    # CUDA device
    if prec == "auto":
        props = torch.cuda.get_device_properties(device)
        return "fp16" if props.major >= 7 else "fp32"
    if prec in ("fp32", "fp16", "bf16"):
        if prec == "bf16" and not torch.cuda.is_bf16_supported():
            _LOGGER.warning("bf16 unsupported on this GPU; falling back to fp16.")
            return "fp16"
        return prec
    raise ValueError(f"Unsupported precision: {precision!r}")


def suggest_safe_settings(
    profile: HardwareProfile,
    requested_resolution: int = 518,
    requested_batch_size: int = 1,
    min_recommended_vram_gb: float = 1.5,
) -> dict[str, Any]:
    """Recommend resolution and batch size given available hardware memory."""
    advice: dict[str, Any] = {
        "resolution": requested_resolution,
        "batch_size": requested_batch_size,
        "device": "cuda" if profile.cuda_available else "cpu",
        "warning": None,
    }
    if profile.cuda_available and profile.vram_free_gb is not None:
        if profile.vram_free_gb < 1.0:
            advice["resolution"] = min(requested_resolution, 256)
            advice["batch_size"] = 1
            advice["warning"] = (
                f"Low free VRAM ({profile.vram_free_gb:.2f} GB). "
                "Recommend resolution <= 256, batch_size=1, or CPU fallback."
            )
        elif profile.vram_free_gb < min_recommended_vram_gb:
            advice["resolution"] = min(requested_resolution, 384)
            advice["batch_size"] = 1
            advice["warning"] = (
                f"Constrained free VRAM ({profile.vram_free_gb:.2f} GB). "
                "Recommend resolution <= 384 and batch_size=1."
            )
    elif profile.ram_available_gb < 2.5:
        advice["resolution"] = min(requested_resolution, 384)
        advice["batch_size"] = 1
        advice["warning"] = (
            f"Low available RAM ({profile.ram_available_gb:.2f} GB). "
            "Recommend resolution <= 384 and batch_size=1."
        )
    return advice


def clear_memory_cache() -> None:
    """Run garbage collection and release cached CUDA memory if available."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class MemoryTracker:
    """Context manager measuring elapsed wall time, peak process RSS, and peak CUDA VRAM."""

    def __init__(self, device: torch.device | None = None) -> None:
        self.device = device
        self._process = psutil.Process(os.getpid())
        self.start_time: float = 0.0
        self.elapsed_ms: float = 0.0
        self.rss_before_mb: float = 0.0
        self.rss_after_mb: float = 0.0
        self.peak_ram_mb: float = 0.0
        self.peak_vram_mb: float = 0.0

    def __enter__(self) -> MemoryTracker:
        self.rss_before_mb = self._process.memory_info().rss / (1024**2)
        if self.device is not None and self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self.device is not None and self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
            self.peak_vram_mb = round(torch.cuda.max_memory_allocated(self.device) / (1024**2), 3)
        self.elapsed_ms = (time.perf_counter() - self.start_time) * 1000.0
        self.rss_after_mb = self._process.memory_info().rss / (1024**2)
        self.peak_ram_mb = round(max(self.rss_before_mb, self.rss_after_mb), 3)
