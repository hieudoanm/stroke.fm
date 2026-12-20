"""Production orchestration for complete-BIDS fMRIPrep preprocessing."""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .download import download_complete_dataset
from .fmriprep import DEFAULT_IMAGE, fmriprep_docker_command

LOGGER = logging.getLogger(__name__)


def latest_snapshot_tag(client: Any, dataset_id: str) -> str:
    """Resolve the latest visible snapshot tag of a dataset."""
    node = client.dataset(dataset_id)
    tag = ((node or {}).get("latestSnapshot") or {}).get("tag")
    if not tag:
        raise ValueError(f"no visible snapshot for {dataset_id}")
    return str(tag)


def process_dataset_fmriprep(
    client: Any,
    dataset_id: str,
    *,
    storage_root: str | Path,
    license_file: str | Path,
    image: str = DEFAULT_IMAGE,
    download_workers: int = 4,
    nprocs: int = 16,
    omp_nthreads: int = 8,
    participant_label: str | None = None,
    window_timepoints: int = 16,
    target_frame_seconds: float = 1.0,
    skip_existing: bool = True,
    cleanup_work: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Download, fMRIPrep, and tensorize one dataset.

    This function is intentionally explicit and production-oriented. ``dry_run`` returns the paths
    and Docker command without downloading data or running containers.
    """
    root = Path(storage_root)
    tag = latest_snapshot_tag(client, dataset_id)
    bids_dir = root / "bids" / dataset_id
    output_dir = root / "fmriprep-output" / dataset_id
    work_dir = root / "fmriprep-work" / dataset_id
    tensor_dir = root / "tensors" / "fmriprep" / dataset_id
    command = fmriprep_docker_command(
        bids_dir=bids_dir,
        output_dir=output_dir,
        work_dir=work_dir,
        license_file=license_file,
        image=image,
        nprocs=nprocs,
        omp_nthreads=omp_nthreads,
        participant_label=participant_label,
    )
    result: dict[str, Any] = {
        "dataset_id": dataset_id,
        "snapshot_tag": tag,
        "bids_dir": str(bids_dir),
        "output_dir": str(output_dir),
        "tensor_dir": str(tensor_dir),
        "docker_command": command,
        "status": "planned",
    }
    existing_tensors = list(tensor_dir.rglob("*.npz")) if tensor_dir.exists() else []
    if skip_existing and existing_tensors:
        result.update(status="skipped-existing", tensor_files=len(existing_tensors))
        return result
    if dry_run:
        return result
    from .preprocess import tensorize_directory

    bids_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    downloaded = download_complete_dataset(
        client, dataset_id, tag, bids_dir, workers=download_workers
    )
    LOGGER.info("%s: downloaded %d files; starting fMRIPrep", dataset_id, len(downloaded))
    subprocess.run(command, check=True)
    tensors = tensorize_directory(
        output_dir,
        tensor_dir,
        window_timepoints=window_timepoints,
        target_frame_seconds=target_frame_seconds,
    )
    if cleanup_work:
        shutil.rmtree(work_dir, ignore_errors=True)
    result.update(status="completed", downloaded_files=len(downloaded), tensor_files=len(tensors))
    return result


def process_datasets(
    client: Any,
    dataset_ids: list[str],
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Process datasets sequentially within one production runner job."""
    results = []
    for dataset_id in dataset_ids:
        try:
            results.append(process_dataset_fmriprep(client, dataset_id, **kwargs))
        except Exception as exc:
            LOGGER.exception("%s: production preprocessing failed", dataset_id)
            results.append(
                {
                    "dataset_id": dataset_id,
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    return results
