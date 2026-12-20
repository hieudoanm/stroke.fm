"""Resumable download helpers for snapshot file URLs."""

from __future__ import annotations

import logging
import shutil
import urllib.request
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath
from typing import Any

LOGGER = logging.getLogger(__name__)


def safe_destination(
    root: str | Path, dataset_id: str, snapshot_tag: str | None, path: str
) -> Path:
    """Join a POSIX dataset path below ``root`` while rejecting traversal."""
    posix = PurePosixPath(path)
    if posix.is_absolute() or ".." in posix.parts:
        raise ValueError(f"unsafe dataset path: {path!r}")
    tag = snapshot_tag or "unknown"
    return Path(root) / dataset_id / tag / Path(*posix.parts)


def download_file(
    url: str,
    destination: str | Path,
    *,
    expected_size: int | None = None,
    timeout: float = 120.0,
) -> Path:
    """Download one URL atomically, resuming a previous partial file when possible."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    if destination.exists():
        if expected_size is None or destination.stat().st_size == expected_size:
            return destination
        destination.unlink()
    headers = {"user-agent": "stroke.fm/0.1"}
    mode = "wb"
    if partial.exists() and partial.stat().st_size > 0:
        headers["range"] = f"bytes={partial.stat().st_size}-"
        mode = "ab"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        # A server that ignores Range returns 200; in that case the partial file is invalid.
        if mode == "ab" and getattr(response, "status", 200) == 200:
            mode = "wb"
        with partial.open(mode) as stream:
            shutil.copyfileobj(response, stream, length=1024 * 1024)
    if expected_size is not None and partial.stat().st_size != expected_size:
        raise OSError(
            f"incomplete download for {destination}: got {partial.stat().st_size}, "
            f"expected {expected_size}"
        )
    partial.replace(destination)
    return destination


def download_entries(
    entries: Iterable[Mapping[str, Any]],
    root: str | Path,
    *,
    workers: int = 4,
) -> list[Path]:
    """Download shard entries below ``root`` and return local paths in input order."""
    entries = list(entries)
    destinations = [
        safe_destination(
            root,
            str(entry.get("dataset_id")),
            None if entry.get("snapshot_tag") is None else str(entry.get("snapshot_tag")),
            str(entry.get("path")),
        )
        for entry in entries
    ]

    def one(index_entry: tuple[int, Mapping[str, Any]]) -> tuple[int, Path]:
        index, entry = index_entry
        url = entry.get("url")
        if not url:
            raise ValueError(f"entry has no URL: {entry.get('dataset_id')}:{entry.get('path')}")
        path = download_file(
            str(url), destinations[index], expected_size=int(entry.get("size") or 0) or None
        )
        LOGGER.info("downloaded %s", path)
        return index, path

    results: list[Path | None] = [None] * len(entries)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = [executor.submit(one, item) for item in enumerate(entries)]
        for future in as_completed(futures):
            index, path = future.result()
            results[index] = path
    return [path for path in results if path is not None]


def dataset_file_entries(client: Any, dataset_id: str, snapshot_tag: str) -> list[dict[str, Any]]:
    """Return every downloadable file in one OpenNeuro snapshot.

    Unlike the model-input catalogue, this retains anatomical images, metadata, events, and other
    files required for a valid BIDS input to fMRIPrep.
    """
    entries: list[dict[str, Any]] = []
    for payload in client.snapshot_files(dataset_id, snapshot_tag):
        if payload.get("directory"):
            continue
        urls = payload.get("urls") or []
        if not urls:
            continue
        entries.append(
            {
                "path": str(payload.get("filename") or ""),
                "size": int(payload.get("size") or 0),
                "url": str(urls[0]),
            }
        )
    entries.sort(key=lambda entry: entry["path"])
    return entries


def download_complete_dataset(
    client: Any,
    dataset_id: str,
    snapshot_tag: str,
    destination: str | Path,
    *,
    workers: int = 4,
) -> list[Path]:
    """Download a complete public snapshot directly through its file URLs."""
    entries = dataset_file_entries(client, dataset_id, snapshot_tag)
    root = Path(destination)
    root.mkdir(parents=True, exist_ok=True)

    def one(entry: Mapping[str, Any]) -> Path:
        posix = PurePosixPath(entry["path"])
        if posix.is_absolute() or ".." in posix.parts:
            raise ValueError(f"unsafe dataset path: {entry['path']!r}")
        return download_file(
            entry["url"],
            root / Path(*posix.parts),
            expected_size=int(entry.get("size") or 0) or None,
        )

    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        return list(executor.map(one, entries))
