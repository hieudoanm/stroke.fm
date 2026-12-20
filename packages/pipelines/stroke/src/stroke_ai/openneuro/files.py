"""BIDS-aware classification of files returned by OpenNeuro snapshot trees."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import PurePosixPath
from typing import Any

_ENTITY_RE = {
    "subject": re.compile(r"(?:^|/)sub-([A-Za-z0-9]+)"),
    "session": re.compile(r"(?:^|/)ses-([A-Za-z0-9]+)"),
    "task": re.compile(r"(?:^|_)task-([A-Za-z0-9]+)"),
    "run": re.compile(r"(?:^|_)run-([A-Za-z0-9]+)"),
    "acquisition": re.compile(r"(?:^|_)acq-([A-Za-z0-9]+)"),
    "space": re.compile(r"(?:^|_)space-([A-Za-z0-9]+)"),
}
_RAW_BOLD_RE = re.compile(r"(?:^|/)sub-[^/]+/(?:ses-[^/]+/)?func/.*_bold\.nii(?:\.gz)?$")
_CIFTI_RE = re.compile(r"_bold\.dtseries\.nii$")
_PREPROC_RE = re.compile(r"_desc-preproc_bold\.nii(?:\.gz)?$")
_EVENTS_RE = re.compile(r"_events\.tsv$")


@dataclass(slots=True)
class OpenNeuroFile:
    """A file in a recursive OpenNeuro snapshot tree.

    In recursive listings OpenNeuro uses ``filename`` for the slash-separated path, despite the
    field name. ``path`` is therefore the canonical local representation.
    """

    path: str
    size: int
    annexed: bool = False
    urls: list[str] = field(default_factory=list)
    object_id: str | None = None
    kind: str = "other"
    entities: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_graphql(cls, payload: Mapping[str, Any]) -> OpenNeuroFile:
        path = str(payload.get("filename") or "")
        return cls(
            path=path,
            size=int(payload.get("size") or 0),
            annexed=bool(payload.get("annexed")),
            urls=[str(url) for url in (payload.get("urls") or [])],
            object_id=None if payload.get("id") is None else str(payload.get("id")),
            kind=classify_path(path),
            entities=extract_bids_entities(path),
        )

    @property
    def download_url(self) -> str | None:
        return self.urls[0] if self.urls else None

    def to_dict(self, *, include_urls: bool = True) -> dict[str, Any]:
        data = asdict(self)
        if not include_urls:
            data.pop("urls", None)
        return data


def extract_bids_entities(path: str) -> dict[str, str]:
    """Extract common BIDS entities from a slash-separated path."""
    entities: dict[str, str] = {}
    for key, pattern in _ENTITY_RE.items():
        if match := pattern.search(path):
            entities[key] = match.group(1)
    return entities


def classify_path(path: str) -> str:
    """Classify model-relevant fMRI files.

    The ordering matters: derivative CIFTI and preprocessed files also end with ``bold`` NIfTI-like
    names, so they are checked before the raw BIDS ``func`` expression.
    """
    normalized = path.replace("\\", "/")
    if _CIFTI_RE.search(normalized):
        if "space-fsLR" in normalized or "space-fsLR" in PurePosixPath(normalized).name:
            return "cifti_fslr_bold"
        return "cifti_bold"
    if _PREPROC_RE.search(normalized):
        return "preproc_bold"
    if _RAW_BOLD_RE.search(normalized):
        return "raw_bold"
    if _EVENTS_RE.search(normalized):
        return "events"
    return "other"


def relevant_file_kinds() -> tuple[str, ...]:
    return ("cifti_fslr_bold", "cifti_bold", "preproc_bold", "raw_bold", "events")


def parse_files(payloads: Iterable[Mapping[str, Any]]) -> list[OpenNeuroFile]:
    """Parse and retain model-relevant files from a recursive snapshot tree."""
    parsed = [OpenNeuroFile.from_graphql(payload) for payload in payloads]
    return [
        file
        for file in parsed
        if file.kind in relevant_file_kinds() and not file.path.endswith("/")
    ]


def inventory(files: Iterable[OpenNeuroFile]) -> dict[str, Any]:
    """Aggregate counts and byte sizes by classified file kind."""
    result: dict[str, Any] = {"counts": {}, "bytes": {}, "total_count": 0, "total_bytes": 0}
    for file in files:
        result["counts"][file.kind] = result["counts"].get(file.kind, 0) + 1
        result["bytes"][file.kind] = result["bytes"].get(file.kind, 0) + file.size
        result["total_count"] += 1
        result["total_bytes"] += file.size
    return result
