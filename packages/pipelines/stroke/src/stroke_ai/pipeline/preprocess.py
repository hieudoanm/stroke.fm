"""Prepare normalized fixed-length fMRI windows.

This module intentionally handles already spatially normalized data. Conversion of raw BOLD to a
standard fsLR/CIFTI representation is the responsibility of fMRIPrep or an equivalent external
pipeline.
"""

from __future__ import annotations

import contextlib
import json
import logging
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

LOGGER = logging.getLogger(__name__)


def temporal_zscore(array: np.ndarray, *, clip: float | None = 5.0) -> np.ndarray:
    """Z-score every channel over time, preserving zero-variance channels as zeros."""
    array = np.asarray(array, dtype=np.float32)
    mean = array.mean(axis=-1, keepdims=True)
    std = array.std(axis=-1, keepdims=True)
    zscored = np.zeros_like(array, dtype=np.float32)
    np.divide(array - mean, std, out=zscored, where=std > 1e-6)
    if clip is not None:
        np.clip(zscored, -clip, clip, out=zscored)
    return zscored


def resample_linear_time(
    array: np.ndarray, *, source_step: float | None, target_step: float = 1.0
) -> np.ndarray:
    """Linearly resample ``(channels, time)`` to a uniform target frame interval.

    Sample centers are used for interpolation. This standardizes model input rate; it does not
    replace temporal filtering, motion censoring, or confound modeling.
    """
    array = np.asarray(array, dtype=np.float32)
    if source_step is None or source_step <= 0 or abs(source_step - target_step) < 1e-6:
        return array
    if target_step <= 0:
        raise ValueError("target_step must be positive")
    frames = array.shape[-1]
    if frames < 2:
        return array
    duration = frames * source_step
    positions = np.arange(target_step / 2, duration, target_step) / source_step - 0.5
    if len(positions) == 0:
        return array[:, :1]
    positions = np.clip(positions, 0.0, frames - 1.0)
    lower = np.floor(positions).astype(int)
    upper = np.minimum(lower + 1, frames - 1)
    weight = (positions - lower).astype(np.float32)[None, :]
    return array[:, lower] * (1 - weight) + array[:, upper] * weight


def make_windows(
    array: np.ndarray,
    *,
    window_timepoints: int,
    stride_timepoints: int | None = None,
) -> np.ndarray:
    """Return complete ``(windows, channels, time)`` slices of a ``(channels, time)`` array."""
    if window_timepoints <= 0:
        raise ValueError("window_timepoints must be positive")
    stride = stride_timepoints or window_timepoints
    if stride <= 0:
        raise ValueError("stride_timepoints must be positive")
    array = np.asarray(array)
    if array.ndim != 2:
        raise ValueError(f"expected (channels, time), got shape {array.shape}")
    if array.shape[-1] < window_timepoints:
        return np.empty((0, array.shape[0], window_timepoints), dtype=array.dtype)
    starts = range(0, array.shape[-1] - window_timepoints + 1, stride)
    return np.stack([array[:, start : start + window_timepoints] for start in starts])


def load_bold_array(path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Load a CIFTI dense timeseries or volumetric NIfTI as ``(channels, time)``.

    CIFTI dense timeseries files store time on the first axis and grayordinates on the second in
    nibabel's array proxy. Volumetric inputs are flattened in voxel order and therefore require a
    subsequent atlas/parcel definition before they are scientifically comparable across subjects.
    """
    try:
        import nibabel as nib
    except ImportError as exc:
        raise RuntimeError(
            "tensor preparation requires the 'data' extra: pip install stroke-fm-pipeline[data]"
        ) from exc

    path = Path(path)
    image = nib.load(path)
    data = np.asarray(image.dataobj, dtype=np.float32)
    name = path.name.lower()
    metadata: dict[str, Any] = {"source_shape": list(data.shape), "input_kind": "unknown"}
    if name.endswith(".dtseries.nii"):
        if data.ndim != 2:
            raise ValueError(f"expected a 2D dense timeseries in {path}, got {data.shape}")
        # Dense timeseries are normally time x grayordinates.
        array = data.T if data.shape[0] < data.shape[1] else data
        metadata["input_kind"] = "cifti_dense_timeseries"
        with contextlib.suppress(Exception):
            metadata["source_frame_seconds"] = float(image.header.get_axis(0).step)
    elif data.ndim == 4:
        array = data.reshape((-1, data.shape[-1]))
        metadata["input_kind"] = "volumetric_nifti_flattened"
        if len(image.header.get_zooms()) >= 4:
            metadata["source_frame_seconds"] = float(image.header.get_zooms()[3])
    elif data.ndim == 2:
        array = data.T if data.shape[0] < data.shape[1] else data
        metadata["input_kind"] = "matrix"
    else:
        raise ValueError(f"unsupported fMRI array shape {data.shape} in {path}")
    return np.asarray(array, dtype=np.float32), metadata


def output_name(source: str | Path) -> str:
    """Filesystem-safe tensor output name preserving the BIDS-ish source stem."""
    name = Path(source).name
    name = re.sub(r"\.nii(\.gz)?$", "", name)
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
    return name + ".npz"


def tensorize_file(
    source: str | Path,
    output_dir: str | Path,
    *,
    window_timepoints: int = 16,
    stride_timepoints: int | None = None,
    clip_z: float = 5.0,
    dtype: str = "float16",
    target_frame_seconds: float = 1.0,
    metadata_extra: Mapping[str, Any] | None = None,
) -> Path | None:
    """Normalize one input and write windows plus a small JSON sidecar.

    Returns None when the run has fewer timepoints than one complete window.
    """
    array, load_metadata = load_bold_array(source)
    array = resample_linear_time(
        array,
        source_step=load_metadata.get("source_frame_seconds"),
        target_step=target_frame_seconds,
    )
    array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    normalized = temporal_zscore(array, clip=clip_z)
    windows = make_windows(
        normalized,
        window_timepoints=window_timepoints,
        stride_timepoints=stride_timepoints,
    )
    if len(windows) == 0:
        LOGGER.warning("skipping %s: fewer than %d timepoints", source, window_timepoints)
        return None
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / output_name(source)
    valid_channels = (normalized.std(axis=-1) > 1e-6).astype(np.bool_)
    np.savez_compressed(
        output,
        windows=windows.astype(dtype),
        valid_channels=valid_channels,
    )
    metadata = {
        **load_metadata,
        "source": str(source),
        "window_timepoints": window_timepoints,
        "stride_timepoints": stride_timepoints or window_timepoints,
        "window_count": int(len(windows)),
        "channel_count": int(normalized.shape[0]),
        "normalization": "temporal_zscore",
        "target_frame_seconds": target_frame_seconds,
        "clip_z": clip_z,
        **dict(metadata_extra or {}),
    }
    output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return output


def tensorize_entries(
    entries: list[Mapping[str, Any]],
    input_root: str | Path,
    output_dir: str | Path,
    **kwargs: Any,
) -> list[Path]:
    """Tensorize already-downloaded shard entries."""
    from .download import safe_destination

    outputs: list[Path] = []
    for entry in entries:
        source = safe_destination(
            input_root,
            str(entry.get("dataset_id")),
            None if entry.get("snapshot_tag") is None else str(entry.get("snapshot_tag")),
            str(entry.get("path")),
        )
        dataset_dir = (
            Path(output_dir)
            / str(entry.get("dataset_id") or "unknown")
            / str(entry.get("snapshot_tag") or "unknown")
        )
        provenance = {
            key: entry.get(key)
            for key in (
                "dataset_id",
                "snapshot_tag",
                "subject",
                "session",
                "task",
                "run",
                "space",
                "kind",
            )
        }
        if result := tensorize_file(source, dataset_dir, metadata_extra=provenance, **kwargs):
            outputs.append(result)
    return outputs


def tensorize_directory(
    input_root: str | Path,
    output_dir: str | Path,
    *,
    pattern: str = "*_bold.dtseries.nii",
    **kwargs: Any,
) -> list[Path]:
    """Tensorize every matching dense-timeseries file below a directory.

    Relative parent directories are preserved so files from different subjects/sessions cannot
    collide. This is intended for local fMRIPrep output trees rather than OpenNeuro snapshots.
    """
    input_root = Path(input_root)
    output_dir = Path(output_dir)
    outputs: list[Path] = []
    for source in sorted(input_root.rglob(pattern)):
        relative_parent = source.parent.relative_to(input_root)
        metadata = {"local_relative_path": str(source.relative_to(input_root))}
        result = tensorize_file(
            source,
            output_dir / relative_parent,
            metadata_extra=metadata,
            **kwargs,
        )
        if result:
            outputs.append(result)
    return outputs
