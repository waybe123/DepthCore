# Security Policy

## Local-First Privacy Guarantees

DepthCore is designed as a local-first computer vision toolkit:

- **No telemetry**: DepthCore contains zero telemetry, analytics, or phone-home reporting.
- **No external image transmission**: Input images, videos, depth maps, and point clouds are processed locally and never uploaded to third-party servers.
- **Safe model loading**: Remote custom code execution (`trust_remote_code`) is disabled by default (`allow_remote_code=False`). DepthCore prefers `safetensors` checkpoints and rejects untrusted pickle weight loading unless explicitly overridden.
- **Input validation & resource limits**: Image file sizes, pixel counts, and maximum spatial dimensions are validated against configurable limits before full decoding to prevent decompression-bomb / memory-exhaustion attacks.
- **Safe path & subprocess handling**: DepthCore does not invoke arbitrary shell strings and does not automatically delete user files.

## Supported Versions

| Version | Supported |
| ------- | --------- |
| 1.0.x   | Yes       |

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories or by opening an issue without disclosing exploit payloads publicly until a fix is released.
