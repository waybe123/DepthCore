"""Configurable logging utilities for DepthCore."""

from __future__ import annotations

import logging
import sys

_LOG_FORMAT = "[%(asctime)s] %(levelname)s %(name)s: %(message)s"


def get_logger(name: str = "depthcore") -> logging.Logger:
    """Return a DepthCore logger configured with a stream handler if none exist."""
    logger = logging.getLogger(name)
    if not logger.handlers and name == "depthcore":
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt="%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def configure_logging(level: int | str = logging.INFO) -> logging.Logger:
    """Configure the root ``depthcore`` logger verbosity level."""
    logger = get_logger("depthcore")
    if isinstance(level, str):
        numeric = getattr(logging, level.upper(), None)
        if not isinstance(numeric, int):
            raise ValueError(f"Unsupported log level: {level!r}")
        level = numeric
    logger.setLevel(level)
    return logger
