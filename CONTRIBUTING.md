# Contributing to DepthCore

Thank you for your interest in contributing to **DepthCore**.

## Development Setup

```bash
git clone https://github.com/waybe123/DepthCore.git
cd DepthCore
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
```

## Code Quality Checks

Run linting and tests before opening a pull request:

```bash
ruff check src tests
pytest
```

## Guidelines

- Maintain strict separation between relative depth and metric depth semantics.
- Label approximate camera intrinsics clearly whenever calibrated intrinsics are not supplied.
- Do not bundle model weights into the repository or Python wheel.
- Include unit tests for any new algorithms, metrics, or CLI options.
