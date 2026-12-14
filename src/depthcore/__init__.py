"""DepthCore: Monocular depth estimation, camera geometry, and 3D vision toolkit."""

from depthcore.config import InferenceConfig, SecurityConfig
from depthcore.effects import DepthEffects
from depthcore.estimator import DepthEstimator, DepthResult
from depthcore.evaluation import DepthEvaluator, DepthMetrics, TemporalMetrics
from depthcore.exceptions import (
    CameraGeometryError,
    DepthCoreError,
    HardwareResourceError,
    InvalidInputError,
    ModelLoadError,
    SecurityValidationError,
    UnsupportedModelError,
    VideoProcessingError,
)
from depthcore.geometry import CameraIntrinsics
from depthcore.hardware import HardwareProfile, detect_hardware, select_device
from depthcore.io_image import LoadedImage, load_image
from depthcore.models import MODEL_REGISTRY, ModelSpec, get_model_spec, list_models
from depthcore.pointcloud import PointCloud, PointCloudGenerator
from depthcore.processing import DepthRefiner, MetricDepthProcessor, RelativeDepthProcessor
from depthcore.video import TemporalDepthFilter, VideoDepthProcessor, VideoDepthSummary

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "CameraGeometryError",
    "CameraIntrinsics",
    "DepthCoreError",
    "DepthEffects",
    "DepthEstimator",
    "DepthEvaluator",
    "DepthMetrics",
    "DepthRefiner",
    "DepthResult",
    "HardwareProfile",
    "HardwareResourceError",
    "InferenceConfig",
    "InvalidInputError",
    "LoadedImage",
    "MODEL_REGISTRY",
    "MetricDepthProcessor",
    "ModelLoadError",
    "ModelSpec",
    "PointCloud",
    "PointCloudGenerator",
    "RelativeDepthProcessor",
    "SecurityConfig",
    "SecurityValidationError",
    "TemporalDepthFilter",
    "TemporalMetrics",
    "UnsupportedModelError",
    "VideoDepthProcessor",
    "VideoDepthSummary",
    "VideoProcessingError",
    "detect_hardware",
    "get_model_spec",
    "list_models",
    "load_image",
    "select_device",
]
