"""Utilities for reproducible training launches."""

from __future__ import annotations

import shlex
from pathlib import Path


def torchrun_command(
    *,
    data_root: str | Path,
    output_root: str | Path,
    config: str | Path | None = None,
    model_config: str | None = None,
    nproc_per_node: int = 1,
    extra_args: list[str] | None = None,
) -> str:
    """Render the torchrun command used by the production workflow."""
    size_args = (
        ["--config", str(config)]
        if config is not None
        else ["--model-config", model_config or "base"]
    )
    args = [
        "torchrun",
        "--standalone",
        f"--nproc_per_node={nproc_per_node}",
        "-m",
        "stroke_model.train",
        "--data-root",
        str(data_root),
        "--output-root",
        str(output_root),
        *size_args,
        *(extra_args or []),
    ]
    return " ".join(shlex.quote(arg) for arg in args)
