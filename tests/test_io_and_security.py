"""Tests for image loading, EXIF orientation, resizing, and security limits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from depthcore.config import SecurityConfig
from depthcore.exceptions import InvalidInputError, SecurityValidationError
from depthcore.io_image import compute_aspect_preserving_size, load_image


@pytest.mark.parametrize("ext", [".png", ".jpg", ".webp", ".bmp", ".tiff"])
def test_load_image_formats(tmp_path: Path, ext: str) -> None:
    arr = np.zeros((48, 64, 3), dtype=np.uint8)
    arr[:, :32, 0] = 200
    arr[:, 32:, 2] = 180
    img_path = tmp_path / f"sample{ext}"
    Image.fromarray(arr, mode="RGB").save(img_path)

    loaded = load_image(img_path)
    assert loaded.width == 64
    assert loaded.height == 48
    assert loaded.rgb.shape == (48, 64, 3)
    assert loaded.rgb.dtype == np.uint8


def test_load_image_numpy_and_pil() -> None:
    gray = np.linspace(0.0, 1.0, 32 * 40, dtype=np.float32).reshape(32, 40)
    loaded_np = load_image(gray)
    assert loaded_np.rgb.shape == (32, 40, 3)
    assert loaded_np.rgb.dtype == np.uint8
    assert loaded_np.original_mode == "L"

    pil_rgba = Image.new("RGBA", (24, 16), (10, 20, 30, 255))
    loaded_pil = load_image(pil_rgba)
    assert loaded_pil.width == 24
    assert loaded_pil.height == 16
    assert loaded_pil.rgb.shape == (16, 24, 3)


def test_exif_orientation_transposed(tmp_path: Path) -> None:
    # Create 40x20 image with Orientation=6 (90 deg CW rotation -> 20x40 when transposed)
    arr = np.zeros((20, 40, 3), dtype=np.uint8)
    arr[:10, :, 0] = 255
    img = Image.fromarray(arr, mode="RGB")
    exif = img.getexif()
    exif[274] = 6  # Rotate 270 CW / 90 CCW stored -> transpose swaps W and H
    path = tmp_path / "oriented.jpg"
    img.save(path, exif=exif)

    loaded = load_image(path)
    assert loaded.exif_transposed is True
    assert loaded.width == 20
    assert loaded.height == 40
    assert loaded.rgb.shape == (40, 20, 3)


def test_security_limits_enforced(tmp_path: Path) -> None:
    arr = np.zeros((100, 100, 3), dtype=np.uint8)
    path = tmp_path / "big.png"
    Image.fromarray(arr).save(path)

    with pytest.raises(SecurityValidationError):
        load_image(path, security=SecurityConfig(max_image_dimension=64))

    with pytest.raises(SecurityValidationError):
        load_image(path, security=SecurityConfig(max_image_pixels=5000))

    with pytest.raises(SecurityValidationError):
        load_image(path, security=SecurityConfig(max_file_size_bytes=10))


def test_invalid_inputs_rejected(tmp_path: Path) -> None:
    with pytest.raises(InvalidInputError):
        load_image(tmp_path / "missing.png")

    bad_arr = np.array([[[np.nan, 0.0, 0.0]]], dtype=np.float32)
    with pytest.raises(InvalidInputError):
        load_image(bad_arr)


def test_aspect_preserving_size() -> None:
    h, w = compute_aspect_preserving_size(480, 640, target_resolution=384, patch_multiple=14)
    assert h % 14 == 0
    assert w % 14 == 0
    assert abs((w / h) - (640 / 480)) < 0.08
