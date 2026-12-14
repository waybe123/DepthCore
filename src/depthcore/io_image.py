"""Safe image input loading, EXIF orientation handling, validation, and resizing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from depthcore.config import SecurityConfig
from depthcore.exceptions import InvalidInputError, SecurityValidationError

SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
)

ImageInput = str | Path | Image.Image | np.ndarray


@dataclass(frozen=True)
class LoadedImage:
    """Validated RGB image container with original geometry metadata."""

    rgb: np.ndarray  # uint8, shape (H, W, 3)
    width: int
    height: int
    source: str
    exif_transposed: bool
    original_mode: str


def _validate_dimensions(width: int, height: int, security: SecurityConfig) -> None:
    if width <= 0 or height <= 0:
        raise InvalidInputError(f"Invalid image dimensions: {width}x{height}.")
    if width > security.max_image_dimension or height > security.max_image_dimension:
        raise SecurityValidationError(
            f"Image dimensions {width}x{height} exceed max_image_dimension={security.max_image_dimension}."
        )
    if width * height > security.max_image_pixels:
        raise SecurityValidationError(
            f"Image pixel count {width * height} exceeds max_image_pixels={security.max_image_pixels}."
        )


def _numpy_to_uint8_rgb(arr: np.ndarray) -> tuple[np.ndarray, str]:
    if not isinstance(arr, np.ndarray):
        raise InvalidInputError("Expected numpy.ndarray.")
    if arr.size == 0:
        raise InvalidInputError("Input numpy array is empty.")
    if arr.ndim == 2:
        arr_rgb = np.stack([arr, arr, arr], axis=-1)
        orig_mode = "L"
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr_rgb = np.repeat(arr, 3, axis=2)
        orig_mode = "L"
    elif arr.ndim == 3 and arr.shape[2] == 3:
        arr_rgb = arr
        orig_mode = "RGB"
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr_rgb = arr[:, :, :3]
        orig_mode = "RGBA"
    else:
        raise InvalidInputError(
            f"Unsupported image array shape {arr.shape}; expected (H, W), (H, W, 3), or (H, W, 4)."
        )

    if np.issubdtype(arr_rgb.dtype, np.floating):
        if not np.all(np.isfinite(arr_rgb)):
            raise InvalidInputError("Input float image contains NaN or Inf values.")
        max_val = float(np.max(arr_rgb))
        min_val = float(np.min(arr_rgb))
        if min_val < 0.0:
            raise InvalidInputError("Input float image contains negative values.")
        if max_val <= 1.0:
            arr_u8 = np.clip(np.round(arr_rgb * 255.0), 0, 255).astype(np.uint8)
        else:
            arr_u8 = np.clip(np.round(arr_rgb), 0, 255).astype(np.uint8)
    elif arr_rgb.dtype == np.uint8:
        arr_u8 = np.ascontiguousarray(arr_rgb)
    elif np.issubdtype(arr_rgb.dtype, np.integer):
        arr_u8 = np.clip(arr_rgb, 0, 255).astype(np.uint8)
    else:
        raise InvalidInputError(f"Unsupported image dtype: {arr_rgb.dtype}.")

    return arr_u8, orig_mode


def load_image(
    source: ImageInput,
    security: SecurityConfig | None = None,
) -> LoadedImage:
    """Load and validate an image from a file path, PIL image, or NumPy array.

    Handles EXIF orientation tags automatically, converts to RGB uint8, and
    enforces file size, dimension, and pixel-count security limits before full decode.
    """
    sec = security or SecurityConfig()
    sec.validate()

    if isinstance(source, np.ndarray):
        height, width = int(source.shape[0]), int(source.shape[1]) if source.ndim >= 2 else (0, 0)
        if source.ndim < 2:
            raise InvalidInputError(f"Expected >= 2D array, got shape {source.shape}.")
        _validate_dimensions(width, height, sec)
        rgb, mode = _numpy_to_uint8_rgb(source)
        return LoadedImage(
            rgb=rgb,
            width=width,
            height=height,
            source="ndarray",
            exif_transposed=False,
            original_mode=mode,
        )

    if isinstance(source, Image.Image):
        width, height = source.size
        _validate_dimensions(width, height, sec)
        orig_mode = source.mode
        exif = source.getexif()
        has_orientation = bool(exif and exif.get(274, 1) != 1)
        transposed = ImageOps.exif_transpose(source)
        rgb_img = transposed.convert("RGB")
        rgb = np.asarray(rgb_img, dtype=np.uint8)
        return LoadedImage(
            rgb=np.ascontiguousarray(rgb),
            width=rgb_img.width,
            height=rgb_img.height,
            source="PIL.Image",
            exif_transposed=has_orientation,
            original_mode=orig_mode,
        )

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists() or not path.is_file():
            raise InvalidInputError(f"Image file does not exist: {path}")
        ext = path.suffix.lower()
        if ext not in SUPPORTED_IMAGE_EXTENSIONS:
            raise InvalidInputError(
                f"Unsupported image extension {ext!r}. Supported: {sorted(SUPPORTED_IMAGE_EXTENSIONS)}"
            )
        file_size = path.stat().st_size
        if file_size == 0:
            raise InvalidInputError(f"Image file is empty: {path}")
        if file_size > sec.max_file_size_bytes:
            raise SecurityValidationError(
                f"File size {file_size} bytes exceeds max_file_size_bytes={sec.max_file_size_bytes}."
            )

        prev_max_pixels = Image.MAX_IMAGE_PIXELS
        Image.MAX_IMAGE_PIXELS = sec.max_image_pixels
        try:
            with Image.open(path) as img:
                _validate_dimensions(img.width, img.height, sec)
                orig_mode = img.mode
                exif = img.getexif()
                has_orientation = bool(exif and exif.get(274, 1) != 1)
                transposed = ImageOps.exif_transpose(img)
                rgb_img = transposed.convert("RGB")
                rgb = np.ascontiguousarray(np.asarray(rgb_img, dtype=np.uint8))
                return LoadedImage(
                    rgb=rgb,
                    width=rgb_img.width,
                    height=rgb_img.height,
                    source=str(path),
                    exif_transposed=has_orientation,
                    original_mode=orig_mode,
                )
        except SecurityValidationError:
            raise
        except Exception as exc:
            raise InvalidInputError(f"Failed to decode image {path}: {exc}") from exc
        finally:
            Image.MAX_IMAGE_PIXELS = prev_max_pixels

    raise InvalidInputError(f"Unsupported image input type: {type(source).__name__}")


def compute_aspect_preserving_size(
    orig_height: int,
    orig_width: int,
    target_resolution: int | tuple[int, int] | None,
    patch_multiple: int = 14,
    fixed_square: bool = False,
) -> tuple[int, int]:
    """Compute a model-compatible (height, width) preserving aspect ratio when allowed."""
    if target_resolution is None:
        return (orig_height, orig_width)

    if isinstance(target_resolution, tuple):
        th, tw = int(target_resolution[0]), int(target_resolution[1])
        if th <= 0 or tw <= 0:
            raise InvalidInputError(f"Target resolution must be positive, got {target_resolution}")
        th = max(patch_multiple, int(round(th / patch_multiple)) * patch_multiple)
        tw = max(patch_multiple, int(round(tw / patch_multiple)) * patch_multiple)
        return (th, tw)

    res = int(target_resolution)
    if res <= 0:
        raise InvalidInputError(f"Target resolution must be positive, got {res}")
    if fixed_square:
        aligned = max(patch_multiple, int(round(res / patch_multiple)) * patch_multiple)
        return (aligned, aligned)

    # Preserve aspect ratio by scaling the shorter side to target_resolution
    scale = res / float(min(orig_height, orig_width))
    new_h = int(round(orig_height * scale))
    new_w = int(round(orig_width * scale))
    # Ensure divisible by patch_multiple while keeping within reasonable bounds
    new_h = max(patch_multiple, int(round(new_h / patch_multiple)) * patch_multiple)
    new_w = max(patch_multiple, int(round(new_w / patch_multiple)) * patch_multiple)
    return (new_h, new_w)


def image_summary(loaded: LoadedImage) -> dict[str, Any]:
    """Return a clean serializable summary of a loaded image."""
    return {
        "source": loaded.source,
        "width": loaded.width,
        "height": loaded.height,
        "original_mode": loaded.original_mode,
        "exif_transposed": loaded.exif_transposed,
        "dtype": str(loaded.rgb.dtype),
        "shape": list(loaded.rgb.shape),
    }
