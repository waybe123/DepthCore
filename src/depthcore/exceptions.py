"""Custom exception hierarchy for DepthCore."""


class DepthCoreError(Exception):
    """Base exception for all DepthCore errors."""


class InvalidInputError(DepthCoreError):
    """Raised when an input image, video, array, or parameter is invalid."""


class SecurityValidationError(DepthCoreError):
    """Raised when an input or model violates security or resource limits."""


class UnsupportedModelError(DepthCoreError):
    """Raised when an unknown or unsupported model identifier is requested."""


class ModelLoadError(DepthCoreError):
    """Raised when loading or initializing a neural depth model fails."""


class HardwareResourceError(DepthCoreError):
    """Raised when GPU/CPU memory or compute resources are insufficient."""


class CameraGeometryError(DepthCoreError):
    """Raised when camera intrinsics or projection geometry are invalid."""


class VideoProcessingError(DepthCoreError):
    """Raised when video decoding, streaming, or encoding fails."""
