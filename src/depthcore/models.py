"""Pretrained depth model registry, metadata catalog, and safe loading helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from depthcore.config import SecurityConfig
from depthcore.exceptions import ModelLoadError, SecurityValidationError, UnsupportedModelError
from depthcore.logging_utils import get_logger

_LOGGER = get_logger("depthcore.models")


@dataclass(frozen=True)
class ModelSpec:
    """Verified metadata specification for a pretrained depth estimation model."""

    model_id: str
    hf_repo_id: str
    architecture: str
    parameter_count: int
    model_size_mb: float
    default_input_resolution: tuple[int, int]
    patch_multiple: int
    depth_type: str  # "relative_inverse" | "metric_meters"
    direction_convention: str  # "higher_is_closer" | "higher_is_farther"
    is_metric: bool
    cpu_compatible: bool
    cuda_compatible: bool
    license: str
    source_url: str
    scene_domain: str = "general"
    max_depth_meters: float | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "depth-anything-v2-small": ModelSpec(
        model_id="depth-anything-v2-small",
        hf_repo_id="depth-anything/Depth-Anything-V2-Small-hf",
        architecture="DPT + DINOv2-Small (ViT-S/14)",
        parameter_count=24_786_881,
        model_size_mb=94.58,
        default_input_resolution=(518, 518),
        patch_multiple=14,
        depth_type="relative_inverse",
        direction_convention="higher_is_closer",
        is_metric=False,
        cpu_compatible=True,
        cuda_compatible=True,
        license="Apache-2.0",
        source_url="https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf",
        scene_domain="general",
        max_depth_meters=None,
        notes="Outputs affine-invariant relative inverse depth (disparity); not metric distance.",
    ),
    "midas-dpt-swinv2-tiny": ModelSpec(
        model_id="midas-dpt-swinv2-tiny",
        hf_repo_id="Intel/dpt-swinv2-tiny-256",
        architecture="DPT + SwinV2-Tiny-256 (MiDaS v3.1)",
        parameter_count=41_828_209,
        model_size_mb=156.17,
        default_input_resolution=(256, 256),
        patch_multiple=32,
        depth_type="relative_inverse",
        direction_convention="higher_is_closer",
        is_metric=False,
        cpu_compatible=True,
        cuda_compatible=True,
        license="MIT",
        source_url="https://huggingface.co/Intel/dpt-swinv2-tiny-256",
        scene_domain="general",
        max_depth_meters=None,
        notes="Outputs relative inverse depth (disparity); fixed 256x256 SwinV2 window geometry.",
    ),
    "depth-anything-v2-metric-indoor-small": ModelSpec(
        model_id="depth-anything-v2-metric-indoor-small",
        hf_repo_id="depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
        architecture="DPT + DINOv2-Small (Metric Indoor Head)",
        parameter_count=24_786_881,
        model_size_mb=94.58,
        default_input_resolution=(518, 518),
        patch_multiple=14,
        depth_type="metric_meters",
        direction_convention="higher_is_farther",
        is_metric=True,
        cpu_compatible=True,
        cuda_compatible=True,
        license="CC-BY-NC-4.0 (Depth Anything V2 metric checkpoints)",
        source_url="https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
        scene_domain="indoor",
        max_depth_meters=20.0,
        notes="Fine-tuned on Hypersim for indoor metric depth in meters (0-20 m).",
    ),
    "depth-anything-v2-metric-outdoor-small": ModelSpec(
        model_id="depth-anything-v2-metric-outdoor-small",
        hf_repo_id="depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
        architecture="DPT + DINOv2-Small (Metric Outdoor Head)",
        parameter_count=24_786_881,
        model_size_mb=94.58,
        default_input_resolution=(518, 518),
        patch_multiple=14,
        depth_type="metric_meters",
        direction_convention="higher_is_farther",
        is_metric=True,
        cpu_compatible=True,
        cuda_compatible=True,
        license="CC-BY-NC-4.0 (Depth Anything V2 metric checkpoints)",
        source_url="https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
        scene_domain="outdoor",
        max_depth_meters=80.0,
        notes="Fine-tuned on Virtual KITTI 2 for outdoor metric depth in meters (0-80 m).",
    ),
}

_ALIASES: dict[str, str] = {
    "depth-anything/depth-anything-v2-small-hf": "depth-anything-v2-small",
    "dav2-small": "depth-anything-v2-small",
    "intel/dpt-swinv2-tiny-256": "midas-dpt-swinv2-tiny",
    "midas-small": "midas-dpt-swinv2-tiny",
    "depth-anything/depth-anything-v2-metric-indoor-small-hf": "depth-anything-v2-metric-indoor-small",
    "dav2-metric-indoor": "depth-anything-v2-metric-indoor-small",
    "depth-anything/depth-anything-v2-metric-outdoor-small-hf": "depth-anything-v2-metric-outdoor-small",
    "dav2-metric-outdoor": "depth-anything-v2-metric-outdoor-small",
}


def list_models() -> list[ModelSpec]:
    """Return all registered depth model specifications."""
    return list(MODEL_REGISTRY.values())


def get_model_spec(model: str) -> ModelSpec:
    """Resolve a model alias or canonical ID to its :class:`ModelSpec`."""
    key = model.strip().lower()
    canonical = _ALIASES.get(key, key)
    if canonical in MODEL_REGISTRY:
        return MODEL_REGISTRY[canonical]
    raise UnsupportedModelError(
        f"Unknown model {model!r}. Available models: {', '.join(MODEL_REGISTRY.keys())}"
    )


def load_hf_depth_model(
    spec: ModelSpec,
    security: SecurityConfig | None = None,
    local_files_only: bool = False,
) -> tuple[Any, Any]:
    """Safely load a Hugging Face depth processor and model using safetensors."""
    sec = security or SecurityConfig()
    sec.validate()
    if sec.allow_remote_code:
        raise SecurityValidationError(
            "allow_remote_code=True is blocked by DepthCore security policy."
        )

    use_safetensors = not sec.allow_unsafe_pickle
    _LOGGER.info(
        "Loading %s (%s) [safetensors=%s, trust_remote_code=False]",
        spec.model_id,
        spec.hf_repo_id,
        use_safetensors,
    )
    try:
        processor = AutoImageProcessor.from_pretrained(
            spec.hf_repo_id,
            trust_remote_code=False,
            local_files_only=local_files_only,
        )
        model = AutoModelForDepthEstimation.from_pretrained(
            spec.hf_repo_id,
            trust_remote_code=False,
            use_safetensors=use_safetensors,
            local_files_only=local_files_only,
        )
    except Exception as exc:
        raise ModelLoadError(
            f"Failed to load model {spec.model_id!r} from {spec.hf_repo_id!r}: {exc}"
        ) from exc

    model.eval()
    return processor, model
