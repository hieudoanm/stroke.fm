"""Checkpoint serialization helpers."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from .config import StrokeModelConfig
from .model import StrokeBrainFoundationModel, parameter_summary


def save_checkpoint(
    path: str | Path,
    *,
    model: StrokeBrainFoundationModel,
    optimizer: torch.optim.Optimizer | None = None,
    epoch: int = 0,
    step: int = 0,
    metrics: Mapping[str, Any] | None = None,
) -> Path:
    """Write a checkpoint containing model state and the exact model config."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "stroke-fm-checkpoint-v1",
        "config": model.config.to_dict(),
        "model_state": model.state_dict(),
        "epoch": epoch,
        "step": step,
        "metrics": dict(metrics or {}),
        "summary": parameter_summary(model),
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    torch.save(payload, path)
    metadata = {
        key: value
        for key, value in payload.items()
        if key not in {"model_state", "optimizer_state"}
    }
    path.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    return path


def load_checkpoint(
    path: str | Path, *, map_location: str | torch.device = "cpu"
) -> tuple[StrokeBrainFoundationModel, dict[str, Any]]:
    """Load a checkpoint into a new model instance."""
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    config = StrokeModelConfig.from_dict(payload["config"])
    model = StrokeBrainFoundationModel(config)
    model.load_state_dict(payload["model_state"])
    return model, payload
