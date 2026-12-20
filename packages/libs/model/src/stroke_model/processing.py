"""Input loading and windowing helpers.

Research-grade preprocessing (motion correction, confound regression, normalization to fsLR,
parcellation, and censoring) belongs upstream. These utilities only load already prepared arrays
and enforce deterministic tensor shapes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def temporal_zscore(array: np.ndarray, *, clip: float | None = 5.0) -> np.ndarray:
    """Z-score each channel over time, preserving zero-variance channels as zeros."""
    array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    array = np.asarray(array, dtype=np.float32)
    mean = array.mean(axis=-1, keepdims=True)
    std = array.std(axis=-1, keepdims=True)
    output = np.zeros_like(array, dtype=np.float32)
    np.divide(array - mean, std, out=output, where=std > 1e-6)
    if clip is not None:
        np.clip(output, -clip, clip, out=output)
    return output


def sliding_windows(
    array: np.ndarray, *, window_timepoints: int, stride_timepoints: int | None = None
) -> np.ndarray:
    """Complete windows shaped ``(windows, channels, time)``."""
    stride = stride_timepoints or window_timepoints
    if array.ndim != 2:
        raise ValueError(f"expected (channels, time), got shape {array.shape}")
    if array.shape[-1] < window_timepoints:
        return np.empty((0, array.shape[0], window_timepoints), dtype=array.dtype)
    starts = range(0, array.shape[-1] - window_timepoints + 1, stride)
    return np.stack([array[:, start : start + window_timepoints] for start in starts])


class FMRIProcessor:
    """Load a dense-timeseries CIFTI/volumetric NIfTI and emit normalized torch windows."""

    def __init__(self, *, clip_z: float | None = 5.0) -> None:
        self.clip_z = clip_z

    @staticmethod
    def load_array(path: str | Path) -> np.ndarray:
        try:
            import nibabel as nib
        except ImportError as exc:
            raise RuntimeError("install stroke-fm-model[data] to load NIfTI/CIFTI files") from exc
        image = nib.load(path)
        data = np.asarray(image.dataobj, dtype=np.float32)
        name = Path(path).name.lower()
        if name.endswith(".dtseries.nii"):
            if data.ndim != 2:
                raise ValueError(f"expected a 2D dense timeseries, got {data.shape}")
            return data.T if data.shape[0] < data.shape[1] else data
        if data.ndim == 4:
            return data.reshape((-1, data.shape[-1]))
        if data.ndim == 2:
            return data.T if data.shape[0] < data.shape[1] else data
        raise ValueError(f"unsupported fMRI array shape {data.shape}")

    def __call__(
        self,
        path: str | Path,
        *,
        window_timepoints: int = 16,
        stride_timepoints: int | None = None,
    ) -> torch.Tensor:
        array = temporal_zscore(self.load_array(path), clip=self.clip_z)
        windows = sliding_windows(
            array,
            window_timepoints=window_timepoints,
            stride_timepoints=stride_timepoints,
        )
        return torch.from_numpy(np.ascontiguousarray(windows, dtype=np.float32))
