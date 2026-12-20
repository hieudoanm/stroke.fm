"""Stroke-aware fMRI foundation model components."""

from .config import StrokeModelConfig, get_preset
from .model import StrokeBrainFoundationModel
from .patchify import patchify, unpatchify

__all__ = [
    "StrokeBrainFoundationModel",
    "StrokeModelConfig",
    "get_preset",
    "patchify",
    "unpatchify",
]
__version__ = "0.1.0"
