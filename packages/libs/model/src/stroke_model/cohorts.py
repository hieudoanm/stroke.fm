"""Stroke-cohort manifest construction from BIDS metadata and tensor sidecars.

The builder deliberately uses metadata and lesion masks only. It never requires raw BOLD data at
manifest-build time; the tensor root is the output of the upstream preprocessing pipeline.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

LOGGER = logging.getLogger(__name__)
MISSING = {"", "n/a", "na", "nan"}
ENTITY_RE = re.compile(r"(sub|ses|task|run)-([A-Za-z0-9]+)")


def read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_tsv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream, dialect="excel-tab"))


def bids_entities(text: str | Path) -> dict[str, str]:
    return dict(ENTITY_RE.findall(str(text)))


def clean(value: Any) -> str:
    return str(value or "").strip()


def is_missing(value: Any) -> bool:
    return clean(value).lower() in MISSING


def numeric(value: Any) -> float | None:
    if is_missing(value):
        return None
    try:
        return float(clean(value))
    except ValueError:
        return None


def load_experiment_config(path: str | Path) -> dict[str, Any]:
    config = read_json(path)
    required = {"dataset_id", "target"}
    missing = sorted(required - set(config))
    if missing:
        raise ValueError(f"cohort config {path} is missing fields: {missing}")
    target = config["target"]
    if "field" not in target and target.get("derived") != "improvement":
        raise ValueError("target must define a field or derived: improvement")
    return config


def expanded_covariate_names(
    participants: list[dict[str, str]], fields: list[str]
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Build deterministic numeric/one-hot covariate specifications."""
    names: list[str] = []
    spec: dict[str, dict[str, Any]] = {}
    for field in fields:
        values = [clean(row.get(field)) for row in participants if not is_missing(row.get(field))]
        numeric_values = [numeric(value) for value in values]
        if values and all(value is not None for value in numeric_values):
            names.append(field)
            spec[field] = {"kind": "numeric"}
            continue
        levels = sorted(set(values))
        spec[field] = {"kind": "categorical", "levels": levels}
        names.extend(f"{field}={level}" for level in levels)
    return names, spec


def encode_covariates(
    row: dict[str, str], spec: dict[str, dict[str, Any]], names: list[str]
) -> dict[str, float]:
    encoded = dict.fromkeys(names, 0.0)
    for field, field_spec in spec.items():
        raw = row.get(field)
        if field_spec["kind"] == "numeric":
            value = numeric(raw)
            if value is not None:
                encoded[field] = float(value)
            continue
        value = clean(raw)
        for level in field_spec.get("levels", []):
            if value == level:
                encoded[f"{field}={level}"] = 1.0
    return encoded


def mask_files(root: str | Path) -> list[Path]:
    root = Path(root)
    if not root.exists():
        return []
    files: list[Path] = []
    for path in root.rglob("*.nii*"):
        name = path.name.lower()
        if ("label-lesion" in name or "desc-lesion_mask" in name) and (
            name.endswith(".nii") or name.endswith(".nii.gz")
        ):
            files.append(path)
    return sorted(files)


def summarize_mask(path: str | Path) -> dict[str, float]:
    """Return affine-space lesion volume and centre coordinates for one binary/probabilistic mask."""
    try:
        import nibabel as nib
    except ImportError as exc:
        raise RuntimeError("lesion summaries require the model package 'data' extra") from exc
    image = nib.load(path)
    data = np.asarray(image.dataobj, dtype=np.float32)
    if data.ndim > 3:
        data = data[..., 0]
    weights = np.clip(np.nan_to_num(data), 0.0, None)
    total = float(weights.sum())
    if total <= 0:
        return {"volume_ml": 0.0, "center_x_mm": 0.0, "center_y_mm": 0.0, "center_z_mm": 0.0}
    zooms = image.header.get_zooms()[:3]
    voxel_ml = float(np.prod(zooms)) / 1000.0
    indices = np.indices(weights.shape).reshape(3, -1).T
    flat = weights.reshape(-1)
    centers_voxel = np.average(indices, axis=0, weights=flat)
    center_mm = nib.affines.apply_affine(image.affine, centers_voxel)
    return {
        "volume_ml": total * voxel_ml,
        "center_x_mm": float(center_mm[0]),
        "center_y_mm": float(center_mm[1]),
        "center_z_mm": float(center_mm[2]),
    }


def lesion_summaries(dataset_root: str | Path) -> dict[str, dict[str, float]]:
    """Aggregate the largest available lesion mask per participant."""
    summaries: dict[str, dict[str, float]] = {}
    grouped: dict[str, list[Path]] = defaultdict(list)
    for path in mask_files(dataset_root):
        subject = bids_entities(path).get("sub")
        if subject:
            grouped[subject].append(path)
    for subject, paths in grouped.items():
        values = []
        for path in paths:
            try:
                values.append(summarize_mask(path))
            except Exception as exc:
                LOGGER.warning("could not summarize lesion mask %s: %s", path, exc)
        if not values:
            continue
        largest = max(values, key=lambda item: item["volume_ml"])
        summaries[subject] = {
            **largest,
            "mask_count": float(len(values)),
            "mask_present": 1.0,
        }
    return summaries


def sidecar_rows(tensor_root: str | Path, dataset_id: str) -> list[dict[str, Any]]:
    """Read tensor sidecars and recover BIDS entities from metadata or paths."""
    rows: list[dict[str, Any]] = []
    for sidecar in sorted(Path(tensor_root).rglob("*.json")):
        npz = sidecar.with_suffix(".npz")
        if not npz.exists():
            continue
        metadata = read_json(sidecar)
        joined = " ".join(str(metadata.get(key) or "") for key in ("source", "local_relative_path"))
        entities = bids_entities(" ".join([str(sidecar), str(npz), joined]))
        row_dataset = str(metadata.get("dataset_id") or "")
        if not row_dataset:
            parts = set(npz.parts) | set(sidecar.parts)
            row_dataset = dataset_id if dataset_id in parts else ""
        if row_dataset and row_dataset != dataset_id:
            continue
        subject = str(metadata.get("subject") or entities.get("sub") or "")
        if not subject:
            continue
        rows.append(
            {
                "tensor_path": str(npz),
                "sidecar_path": str(sidecar),
                "dataset_id": dataset_id,
                "participant_id": subject if subject.startswith("sub-") else f"sub-{subject}",
                "session": str(metadata.get("session") or entities.get("ses") or ""),
                "task": str(metadata.get("task") or entities.get("task") or ""),
                "run": str(metadata.get("run") or entities.get("run") or ""),
                "metadata": metadata,
            }
        )
    return rows


def target_value(row: dict[str, str], target_config: dict[str, Any]) -> Any:
    if target_config.get("derived") == "improvement":
        pre = numeric(row.get(target_config.get("baseline_field", "pre_score")))
        post = numeric(row.get(target_config.get("outcome_field", "post_score")))
        if pre is None or post is None:
            return None
        return pre - post
    value = row.get(str(target_config.get("field") or ""))
    if target_config.get("type", "regression") == "regression":
        return numeric(value)
    return None if is_missing(value) else clean(value)


def build_manifest(
    *,
    config: dict[str, Any],
    bids_dataset_root: str | Path,
    tensor_root: str | Path,
) -> dict[str, Any]:
    """Join participant metadata, lesion covariates, and tensor files for one experiment."""
    dataset_id = str(config["dataset_id"])
    participants_path = Path(bids_dataset_root) / "participants.tsv"
    if not participants_path.exists():
        nested = list(Path(bids_dataset_root).rglob("participants.tsv"))
        if nested:
            participants_path = nested[0]
    participants = read_tsv(participants_path) if participants_path.exists() else []
    by_participant = {
        clean(row.get("participant_id")): row
        for row in participants
        if clean(row.get("participant_id"))
    }
    covariate_fields = list(config.get("covariates") or [])
    covariate_names, spec = expanded_covariate_names(participants, covariate_fields)
    lesion_names = [
        "lesion_volume_ml",
        "lesion_mask_count",
        "lesion_mask_present",
        "lesion_center_x_mm",
        "lesion_center_y_mm",
        "lesion_center_z_mm",
    ]
    include_lesions = bool(config.get("include_lesion_covariates", True))
    if include_lesions:
        covariate_names.extend(lesion_names)
    lesions = lesion_summaries(bids_dataset_root) if include_lesions else {}
    rows: list[dict[str, Any]] = []
    dropped = {"missing_participant": 0, "missing_target": 0, "filtered": 0}
    sessions = set(config.get("sessions") or [])
    tasks = set(config.get("tasks") or [])
    for scan in sidecar_rows(tensor_root, dataset_id):
        participant = by_participant.get(scan["participant_id"])
        if participant is None:
            dropped["missing_participant"] += 1
            continue
        if sessions and scan["session"] not in sessions:
            dropped["filtered"] += 1
            continue
        if tasks and scan["task"] not in tasks:
            dropped["filtered"] += 1
            continue
        target = target_value(participant, dict(config["target"]))
        if target is None:
            dropped["missing_target"] += 1
            continue
        covariates = encode_covariates(participant, spec, covariate_names)
        if include_lesions:
            lesion = (
                lesions.get(scan["participant_id"].removeprefix("sub-"))
                or lesions.get(scan["participant_id"])
                or {}
            )
            covariates.update(
                {
                    "lesion_volume_ml": float(lesion.get("volume_ml", 0.0)),
                    "lesion_mask_count": float(lesion.get("mask_count", 0.0)),
                    "lesion_mask_present": float(lesion.get("mask_present", 0.0)),
                    "lesion_center_x_mm": float(lesion.get("center_x_mm", 0.0)),
                    "lesion_center_y_mm": float(lesion.get("center_y_mm", 0.0)),
                    "lesion_center_z_mm": float(lesion.get("center_z_mm", 0.0)),
                }
            )
        rows.append(
            {
                key: scan[key]
                for key in (
                    "tensor_path",
                    "sidecar_path",
                    "dataset_id",
                    "participant_id",
                    "session",
                    "task",
                    "run",
                )
            }
            | {"target": target, "covariates": covariates}
        )
    return {
        "format": "stroke-fm-cohort-manifest-v1",
        "dataset_id": dataset_id,
        "experiment": config.get("experiment") or config.get("name") or dataset_id,
        "task_type": config["target"].get("type", "regression"),
        "target": config["target"],
        "bids_dataset_root": str(bids_dataset_root),
        "tensor_root": str(tensor_root),
        "covariate_names": covariate_names,
        "scan_count": len(rows),
        "participant_count": len({row["participant_id"] for row in rows}),
        "dropped": dropped,
        "rows": rows,
    }


def write_manifest(manifest: dict[str, Any], output: str | Path) -> Path:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stroke-fm-cohort")
    parser.add_argument("--config", type=Path, required=True, help="cohort experiment JSON")
    parser.add_argument("--bids-dataset-root", type=Path, required=True)
    parser.add_argument("--tensor-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = build_manifest(
        config=load_experiment_config(args.config),
        bids_dataset_root=args.bids_dataset_root,
        tensor_root=args.tensor_root,
    )
    write_manifest(manifest, args.output)
    print(
        json.dumps(
            {
                key: manifest[key]
                for key in (
                    "experiment",
                    "dataset_id",
                    "scan_count",
                    "participant_count",
                    "dropped",
                )
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
