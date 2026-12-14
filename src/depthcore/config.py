"""Configuration and security policy dataclasses for DepthCore."""

from __future__ import annotations

from dataclasses import dataclass

from depthcore.exceptions import SecurityValidationError


@dataclass(frozen=True)
class SecurityConfig:
    """Local-first safety and resource boundary limits.

    Attributes:
        max_file_size_bytes: Maximum allowed input file size in bytes (default 250 MB).
        max_image_dimension: Maximum allowed width or height in pixels (default 8192).
        max_image_pixels: Maximum total pixel count (W * H) to guard against
            decompression bombs (default 40 MP).
        allow_remote_code: Whether Hugging Face custom remote Python execution is
            allowed. Must remain ``False`` by default for safe model loading.
        allow_unsafe_pickle: Whether legacy pickle checkpoints are allowed if
            safetensors are unavailable. Disabled by default.
    """

    max_file_size_bytes: int = 250 * 1024 * 1024
    max_image_dimension: int = 8192
    max_image_pixels: int = 40_000_000
    allow_remote_code: bool = False
    allow_unsafe_pickle: bool = False

    def validate(self) -> None:
        if self.max_file_size_bytes <= 0:
            raise SecurityValidationError("max_file_size_bytes must be positive.")
        if self.max_image_dimension <= 0:
            raise SecurityValidationError("max_image_dimension must be positive.")
        if self.max_image_pixels <= 0:
            raise SecurityValidationError("max_image_pixels must be positive.")


@dataclass(frozen=True)
class InferenceConfig:
    """Inference execution configuration."""

    device: str = "auto"
    precision: str = "auto"
    resolution: int | tuple[int, int] | None = None
    batch_size: int = 1
    fallback_to_cpu: bool = True
    local_files_only: bool = False
