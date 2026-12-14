"""Tests for DepthEstimator, DepthResult, CLI commands, and real pretrained inference."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from depthcore.cli import main as cli_main
from depthcore.config import SecurityConfig
from depthcore.estimator import DepthEstimator
from depthcore.exceptions import SecurityValidationError


class _FakeProcessor:
    def __call__(self, images: list[Any], return_tensors: str = "pt", do_resize: bool = False) -> dict[str, torch.Tensor]:
        arrs = [np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0 for im in images]
        tensor = torch.from_numpy(np.stack(arrs, axis=0))
        return {"pixel_values": tensor}


class _FakeModel:
    def to(self, device: torch.device) -> _FakeModel:
        return self

    def eval(self) -> _FakeModel:
        return self

    def __call__(self, pixel_values: torch.Tensor) -> SimpleNamespace:
        # Output simple gradient disparity proportional to red channel + y position
        b, _, h, w = pixel_values.shape
        out = pixel_values[:, 0, :, :] + 1.0
        return SimpleNamespace(predicted_depth=out)


def test_estimator_mocked_pipeline_and_saves(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "depthcore.estimator.load_hf_depth_model",
        lambda spec, security=None, local_files_only=False: (_FakeProcessor(), _FakeModel()),
    )
    img = np.zeros((60, 80, 3), dtype=np.uint8)
    img[:30, :, 0] = 220

    with DepthEstimator(model="depth-anything-v2-small", device="cpu") as est:
        res = est.predict(img, resolution=256)
        assert res.shape == (60, 80)
        assert res.unit == "relative"
        assert res.is_metric is False
        assert res.direction_convention == "higher_is_closer"

        npy_p = res.save_depth(tmp_path / "d.npy")
        npz_p = res.save_depth(tmp_path / "d.npz")
        png_p = res.save_depth(tmp_path / "d16.png")
        tif_p = res.save_depth(tmp_path / "d.tiff")
        vis_p = res.save_visualization(tmp_path / "vis.png")
        for p in (npy_p, npz_p, png_p, tif_p, vis_p):
            assert p.exists() and p.stat().st_size > 0

        cal = res.to_metric(scale=2.0, shift=0.5)
        assert cal.is_metric is True
        assert cal.unit == "meters"
        assert cal.direction_convention == "higher_is_farther"

        batch = est.predict_batch([img, img], batch_size=2, resolution=256)
        assert len(batch) == 2


def test_security_rejects_remote_code() -> None:
    with pytest.raises(SecurityValidationError):
        from depthcore.models import get_model_spec, load_hf_depth_model

        load_hf_depth_model(
            get_model_spec("depth-anything-v2-small"),
            security=SecurityConfig(allow_remote_code=True),
        )


def test_cli_offline_commands(tmp_path: Any, capsys: pytest.CaptureFixture[str]) -> None:
    img_path = tmp_path / "rgb.png"
    depth_path = tmp_path / "depth.npy"
    gt_path = tmp_path / "gt.npy"

    rgb = np.full((32, 40, 3), 128, dtype=np.uint8)
    Image.fromarray(rgb).save(img_path)
    depth = np.linspace(1.0, 5.0, 32 * 40, dtype=np.float32).reshape(32, 40)
    np.save(depth_path, depth)
    np.save(gt_path, depth)

    assert cli_main(["inspect", "--input", str(img_path)]) == 0
    inspect_out = json.loads(capsys.readouterr().out)
    assert inspect_out["input"]["width"] == 40

    assert cli_main(["refine", str(depth_path), "--image", str(img_path), "--output", str(tmp_path / "ref.npy")]) == 0
    assert (tmp_path / "ref.npy").exists()
    capsys.readouterr()

    assert cli_main(["pointcloud", str(depth_path), "--image", str(img_path), "--output", str(tmp_path / "pc.ply")]) == 0
    assert (tmp_path / "pc.ply").exists()
    capsys.readouterr()

    assert cli_main(["effects", str(img_path), str(depth_path), "--effect", "fog", "--output", str(tmp_path / "fog.png")]) == 0
    assert (tmp_path / "fog.png").exists()
    capsys.readouterr()

    assert cli_main(["evaluate", str(depth_path), str(gt_path), "--alignment", "none"]) == 0
    eval_out = json.loads(capsys.readouterr().out)
    assert eval_out["abs_rel"] == 0.0


@pytest.mark.slow
def test_real_pretrained_cpu_and_cuda_inference(tmp_path: Any) -> None:
    rng = np.random.default_rng(123)
    rgb = rng.integers(30, 220, size=(240, 320, 3), dtype=np.uint8)
    img_path = tmp_path / "real_test.png"
    Image.fromarray(rgb).save(img_path)

    est_cpu = DepthEstimator(model="depth-anything-v2-small", device="cpu", resolution=256)
    try:
        res_cpu = est_cpu.predict(img_path)
        assert res_cpu.shape == (240, 320)
        assert np.all(np.isfinite(res_cpu.depth))
    finally:
        est_cpu.unload()

    if torch.cuda.is_available():
        est_gpu = DepthEstimator(model="depth-anything-v2-small", device="cuda", precision="fp16", resolution=256)
        try:
            res_gpu = est_gpu.predict(img_path)
            assert res_gpu.shape == (240, 320)
            assert "cuda" in res_gpu.device
            assert np.all(np.isfinite(res_gpu.depth))
        finally:
            est_gpu.unload()
