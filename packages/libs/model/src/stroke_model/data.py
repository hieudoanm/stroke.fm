"""Torch datasets for tensor shards and deterministic smoke training."""

from __future__ import annotations

from bisect import bisect_right
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class NPZWindowDataset(Dataset[torch.Tensor]):
    """Windows stored in compressed ``.npz`` files below a root.

    Each file must contain ``windows`` shaped ``(windows, channels, time)``. The dataset keeps one
    file open at a time per worker process through a small one-entry cache, which is adequate for
    sharded training while avoiding an upfront copy of the whole corpus.
    """

    def __init__(self, root: str | Path, *, return_valid_channels: bool = False) -> None:
        self.root = Path(root)
        self.return_valid_channels = return_valid_channels
        self.files = sorted(self.root.rglob("*.npz"))
        if not self.files:
            raise FileNotFoundError(f"no .npz tensor shards below {self.root}")
        counts: list[int] = []
        for path in self.files:
            with np.load(path) as archive:
                if "windows" not in archive:
                    raise ValueError(f"{path} does not contain a 'windows' array")
                counts.append(int(archive["windows"].shape[0]))
        self.counts = counts
        self.cumulative = np.cumsum(counts).tolist()
        self._cache_index: int | None = None
        self._cache: np.ndarray | None = None
        self._valid_cache: np.ndarray | None = None

    def __len__(self) -> int:
        return int(self.cumulative[-1])

    def _arrays(self, file_index: int) -> tuple[np.ndarray, np.ndarray | None]:
        if self._cache_index != file_index or self._cache is None:
            with np.load(self.files[file_index]) as archive:
                self._cache = np.asarray(archive["windows"], dtype=np.float32)
                self._valid_cache = (
                    np.asarray(archive["valid_channels"], dtype=np.bool_)
                    if "valid_channels" in archive
                    else None
                )
            self._cache_index = file_index
        return self._cache, self._valid_cache

    def __getitem__(self, index: int):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        file_index = bisect_right(self.cumulative, index)
        previous = 0 if file_index == 0 else self.cumulative[file_index - 1]
        row = index - previous
        windows, valid_channels = self._arrays(file_index)
        window = torch.from_numpy(np.array(windows[row], dtype=np.float32))
        if not self.return_valid_channels:
            return window
        if valid_channels is None:
            valid = torch.ones(window.shape[0], dtype=torch.bool)
        else:
            valid = torch.from_numpy(np.array(valid_channels, dtype=np.bool_))
        return window, valid


def collate_windows(batch: list[torch.Tensor]) -> torch.Tensor:
    """Collate windows, zero-padding rare channel/time differences within a batch."""
    if any(item.ndim != 2 for item in batch):
        raise ValueError("each window must have shape (channels, time)")
    channels = max(item.shape[0] for item in batch)
    timepoints = max(item.shape[1] for item in batch)
    output = torch.zeros(len(batch), channels, timepoints, dtype=batch[0].dtype)
    for index, item in enumerate(batch):
        output[index, : item.shape[0], : item.shape[1]] = item
    return output


def collate_window_samples(
    batch: list,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Collate tensors or ``(window, valid_channels)`` pairs from NPZ shards."""
    if not batch:
        raise ValueError("empty batch")
    if not isinstance(batch[0], tuple):
        return collate_windows(batch), None
    windows = [item[0] for item in batch]
    valid_items = [item[1] for item in batch]
    x = collate_windows(windows)
    channels = x.shape[1]
    valid = torch.zeros(len(batch), channels, dtype=torch.bool)
    for index, item in enumerate(valid_items):
        valid[index, : item.shape[0]] = item.bool()
    return x, valid


class SyntheticStrokeDataset(Dataset[torch.Tensor]):
    """Deterministic synthetic windows with occasional zeroed contiguous channel spans.

    The zeroed spans are a crude stand-in for missing/lesioned coverage and exist only to exercise
    the training path in CI. They are not a biological lesion simulator.
    """

    def __init__(
        self,
        *,
        length: int = 256,
        channels: int = 128,
        timepoints: int = 16,
        seed: int = 0,
    ) -> None:
        self.length = length
        self.channels = channels
        self.timepoints = timepoints
        self.seed = seed

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> torch.Tensor:
        generator = torch.Generator().manual_seed(self.seed * 1_000_003 + index)
        time = torch.linspace(0, 1, self.timepoints)
        phase = torch.rand(self.channels, 1, generator=generator) * 2 * torch.pi
        frequency = 1 + torch.rand(self.channels, 1, generator=generator) * 3
        signal = torch.sin(2 * torch.pi * frequency * time + phase)
        noise = 0.3 * torch.randn(self.channels, self.timepoints, generator=generator)
        x = signal + noise
        if index % 3 == 0:
            start = int(torch.randint(0, self.channels - 8, (1,), generator=generator))
            width = int(torch.randint(4, 12, (1,), generator=generator))
            x[start : start + width] = 0
        return x.float()


def write_synthetic_npz(root: str | Path, *, files: int = 2, windows_per_file: int = 16) -> Path:
    """Write small synthetic tensor shards in the same format as preprocessing output."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    dataset = SyntheticStrokeDataset(length=files * windows_per_file)
    for file_index in range(files):
        start = file_index * windows_per_file
        windows = torch.stack(
            [dataset[index] for index in range(start, start + windows_per_file)]
        ).numpy()
        np.savez_compressed(root / f"synthetic-{file_index:03d}.npz", windows=windows)
    return root
