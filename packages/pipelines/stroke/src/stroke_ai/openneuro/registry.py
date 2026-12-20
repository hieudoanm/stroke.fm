"""Read and write the fixed OpenNeuro dataset registry."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

_DATASET_ID_RE = re.compile(r"^ds\d{6}$")
_LIST_ITEM_RE = re.compile(r"^\s+-\s*([^\s#]+)\s*(?:#.*)?$")


def read_dataset_allowlist(path: str | Path) -> list[str]:
    """Read validated dataset IDs from the registry's block-list allowlist."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    try:
        start = next(
            index for index, line in enumerate(lines) if line.startswith("dataset_allowlist:")
        )
    except StopIteration as exc:
        raise ValueError("registry is missing dataset_allowlist") from exc

    ids: list[str] = []
    for line in lines[start + 1 :]:
        if line and not line.startswith((" ", "\t", "#")):
            break
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        match = _LIST_ITEM_RE.match(line)
        if not match:
            raise ValueError(f"invalid dataset_allowlist entry: {line.strip()}")
        dataset_id = match.group(1).strip().strip("\"'")
        if not _DATASET_ID_RE.fullmatch(dataset_id):
            raise ValueError(f"invalid OpenNeuro dataset ID in registry: {dataset_id}")
        ids.append(dataset_id)
    if not ids:
        raise ValueError("dataset_allowlist must contain at least one dataset ID")
    return ids


def _comment(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).replace("#", "").strip()


def write_dataset_registry(
    records: Iterable[Mapping[str, Any]],
    path: str | Path,
    *,
    endpoint: str = "https://openneuro.org/crn/graphql",
    modality: str = "MRI",
    page_size: int = 100,
    workers: int = 8,
) -> tuple[Path, int]:
    """Write the fixed registry from catalogue records and return its path and size."""
    rows = sorted(
        (record for record in records if record.get("has_fmri") and not record.get("error")),
        key=lambda record: str(record.get("dataset_id") or ""),
    )
    lines = [
        f"endpoint: {endpoint}",
        f"modality: {modality}",
        f"page_size: {page_size}",
        f"workers: {workers}",
        "include_files: true",
        "# Fixed registry used by default workflow runs. Refresh metadata with scripts/update-openneuro-registry.sh.",
        "dataset_allowlist:",
    ]
    for record in rows:
        name = _comment(record.get("name"))
        suffix = f" # {name}" if name else ""
        lines.append(f"  - {record['dataset_id']}{suffix}")
    lines.extend(
        [
            "# Prefer fsLR CIFTI. Raw BOLD remains in the catalogue for audit and future fMRIPrep runs.",
            "preferred_input: cifti",
            "include_raw_fallback: true",
            "",
        ]
    )
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    return output, len(rows)
