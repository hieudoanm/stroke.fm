"""fMRIPrep command construction for production self-hosted runners."""

from __future__ import annotations

import shlex
from collections.abc import Sequence
from pathlib import Path

DEFAULT_IMAGE = "nipreps/fmriprep:25.2.8"


def fmriprep_docker_command(
    *,
    bids_dir: str | Path,
    output_dir: str | Path,
    work_dir: str | Path,
    license_file: str | Path,
    image: str = DEFAULT_IMAGE,
    nprocs: int = 16,
    omp_nthreads: int = 8,
    participant_label: str | None = None,
    extra_args: Sequence[str] = (),
) -> list[str]:
    """Return a Docker command producing fsLR 91k CIFTI dense timeseries.

    FreeSurfer reconstruction is intentionally not disabled: it is required for surface projection
    and CIFTI generation. The license file is mounted read-only at ``/license.txt``.
    """
    command = [
        "docker",
        "run",
        "--rm",
        "-v",
        f"{Path(bids_dir).resolve()}:/data:ro",
        "-v",
        f"{Path(output_dir).resolve()}:/out",
        "-v",
        f"{Path(work_dir).resolve()}:/work",
        "-v",
        f"{Path(license_file).resolve()}:/license.txt:ro",
        image,
        "/data",
        "/out",
        "participant",
        "--fs-license-file",
        "/license.txt",
        "--work-dir",
        "/work",
        "--output-spaces",
        "fsLR",
        "--cifti-output",
        "91k",
        "--nprocs",
        str(nprocs),
        "--omp-nthreads",
        str(omp_nthreads),
    ]
    if participant_label:
        command.extend(["--participant-label", participant_label])
    command.extend(extra_args)
    return command


def shell_command(command: Sequence[str]) -> str:
    """Quote a command for display or use in a workflow shell."""
    return " ".join(shlex.quote(part) for part in command)
