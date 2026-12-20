"""Participant-disjoint supervised datasets for stroke fine-tuning."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


def load_manifest(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def covariate_vector(row: dict[str, Any], names: list[str]) -> np.ndarray:
    values = row.get("covariates") or {}
    return np.asarray([float(values.get(name, 0.0)) for name in names], dtype=np.float32)


def classification_labels(rows: list[dict[str, Any]]) -> dict[str, int]:
    return {
        label: index for index, label in enumerate(sorted({str(row["target"]) for row in rows}))
    }


def target_value(
    row: dict[str, Any], task_type: str, labels: dict[str, int] | None = None
) -> float | int:
    if task_type == "classification":
        if labels is None:
            raise ValueError("classification labels are required")
        return labels[str(row["target"])]
    return float(row["target"])


class SupervisedWindowDataset(Dataset):
    """Flatten windows across scans while retaining scan/participant provenance.

    The split is always defined over scan rows upstream; this dataset never mixes participants
    across a split because callers pass only rows assigned to that split.
    """

    def __init__(
        self,
        rows: list[dict[str, Any]],
        *,
        covariate_names: list[str],
        task_type: str,
        labels: dict[str, int] | None = None,
        covariate_mean: np.ndarray | None = None,
        covariate_std: np.ndarray | None = None,
    ) -> None:
        self.rows = rows
        self.covariate_names = covariate_names
        self.task_type = task_type
        self.labels = labels or {}
        self.covariate_mean = covariate_mean
        self.covariate_std = covariate_std
        self.scan_counts: list[int] = []
        for row in rows:
            with np.load(row["tensor_path"]) as archive:
                if "windows" not in archive:
                    raise ValueError(f"{row['tensor_path']} does not contain windows")
                self.scan_counts.append(int(archive["windows"].shape[0]))
        self.entries = [
            (scan_index, window_index)
            for scan_index, count in enumerate(self.scan_counts)
            for window_index in range(count)
        ]
        self._cache_index: int | None = None
        self._cache: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.entries)

    def _scan_windows(self, scan_index: int) -> np.ndarray:
        if self._cache_index != scan_index or self._cache is None:
            with np.load(self.rows[scan_index]["tensor_path"]) as archive:
                self._cache = np.asarray(archive["windows"], dtype=np.float32)
            self._cache_index = scan_index
        return self._cache

    def covariates(self, row: dict[str, Any]) -> torch.Tensor:
        vector = covariate_vector(row, self.covariate_names)
        if self.covariate_mean is not None and self.covariate_std is not None:
            vector = (vector - self.covariate_mean) / self.covariate_std
        return torch.from_numpy(np.asarray(vector, dtype=np.float32))

    def __getitem__(self, index: int):
        scan_index, window_index = self.entries[index]
        row = self.rows[scan_index]
        window = torch.from_numpy(
            np.asarray(self._scan_windows(scan_index)[window_index], dtype=np.float32)
        )
        target = target_value(row, self.task_type, self.labels)
        if self.task_type == "classification":
            target_tensor = torch.tensor(int(target), dtype=torch.long)
        else:
            target_tensor = torch.tensor(float(target), dtype=torch.float32)
        return {
            "window": window,
            "covariates": self.covariates(row),
            "target": target_tensor,
            "scan_index": scan_index,
            "participant_id": row["participant_id"],
        }


def collate_supervised(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Pad rare shape differences and collate dictionary samples."""
    channels = max(item["window"].shape[0] for item in batch)
    timepoints = max(item["window"].shape[1] for item in batch)
    x = torch.zeros(len(batch), channels, timepoints, dtype=torch.float32)
    for index, item in enumerate(batch):
        window = item["window"]
        x[index, : window.shape[0], : window.shape[1]] = window
    targets = torch.stack([item["target"] for item in batch])
    return {
        "window": x,
        "covariates": torch.stack([item["covariates"] for item in batch]),
        "target": targets,
        "scan_index": torch.tensor([item["scan_index"] for item in batch], dtype=torch.long),
        "participant_id": [item["participant_id"] for item in batch],
    }


def participant_target_map(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Return one consistent target per participant, rejecting ambiguous supervised rows."""
    targets: dict[str, Any] = {}
    for row in rows:
        participant = row["participant_id"]
        target = row["target"]
        if participant in targets and targets[participant] != target:
            raise ValueError(f"participant {participant} has conflicting supervised targets")
        targets[participant] = target
    return targets


def indices_for_assignments(
    rows: list[dict[str, Any]], assignments: dict[str, set[str]]
) -> dict[str, list[int]]:
    output: dict[str, list[int]] = {split: [] for split in assignments}
    for index, row in enumerate(rows):
        for split, members in assignments.items():
            if row["participant_id"] in members:
                output[split].append(index)
                break
    return output


def stratified_participant_holdout(
    rows: list[dict[str, Any]],
    *,
    val_fraction: float = 0.15,
    test_fraction: float = 0.2,
    seed: int = 33,
) -> dict[str, list[int]]:
    """Class-stratified participant-disjoint holdout.

    Rare classes cannot always appear in every partition; singletons remain in training rather
    than pretending that one-participant validation evidence exists.
    """
    targets = participant_target_map(rows)
    participants = sorted(targets)
    if len(participants) < 3:
        raise ValueError("participant-disjoint validation requires at least three participants")
    grouped: dict[str, list[str]] = defaultdict(list)
    for participant in participants:
        grouped[str(targets[participant])].append(participant)
    assignments: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    rng = random.Random(seed)
    for target in sorted(grouped):
        members = grouped[target][:]
        rng.shuffle(members)
        count = len(members)
        if count >= 3:
            test_count = max(1, round(count * test_fraction))
            val_count = max(1, round(count * val_fraction))
            while test_count + val_count >= count:
                if test_count >= val_count and test_count > 1:
                    test_count -= 1
                elif val_count > 1:
                    val_count -= 1
                else:
                    break
        elif count == 2:
            test_count, val_count = 1, 0
        else:
            test_count, val_count = 0, 0
        assignments["test"].update(members[:test_count])
        assignments["val"].update(members[test_count : test_count + val_count])
        assignments["train"].update(members[test_count + val_count :])

    # Degenerate tiny cohorts can still leave a partition empty after per-class protection.
    # Move participants only as needed while preserving disjointness.
    for split in ("test", "val"):
        if not assignments[split] and assignments["train"]:
            participant = sorted(assignments["train"])[-1]
            assignments["train"].remove(participant)
            assignments[split].add(participant)
    if not assignments["train"]:
        donor = "test" if len(assignments["test"]) >= len(assignments["val"]) else "val"
        if assignments[donor]:
            participant = sorted(assignments[donor])[-1]
            assignments[donor].remove(participant)
            assignments["train"].add(participant)
    return indices_for_assignments(rows, assignments)


def stratified_train_validation_split(
    rows: list[dict[str, Any]], *, val_fraction: float = 0.15, seed: int = 33
) -> dict[str, list[int]]:
    """Class-stratified participant-disjoint train/validation split."""
    targets = participant_target_map(rows)
    grouped: dict[str, list[str]] = defaultdict(list)
    for participant, target in sorted(targets.items()):
        grouped[str(target)].append(participant)
    assignments: dict[str, set[str]] = {"train": set(), "val": set()}
    rng = random.Random(seed)
    for target in sorted(grouped):
        members = grouped[target][:]
        rng.shuffle(members)
        if len(members) == 1:
            val_count = 0
        else:
            val_count = max(1, round(len(members) * val_fraction))
            val_count = min(val_count, len(members) - 1)
        assignments["val"].update(members[:val_count])
        assignments["train"].update(members[val_count:])
    if not assignments["val"] and assignments["train"]:
        participant = sorted(assignments["train"])[-1]
        assignments["train"].remove(participant)
        assignments["val"].add(participant)
    return indices_for_assignments(rows, assignments)


def stratified_participant_folds(
    rows: list[dict[str, Any]], *, folds: int = 5, seed: int = 33
) -> list[dict[str, list[int]]]:
    """Class-stratified participant-disjoint round-robin folds."""
    targets = participant_target_map(rows)
    participants = sorted(targets)
    if len(participants) < folds:
        raise ValueError(f"only {len(participants)} participants for {folds} folds")
    grouped: dict[str, list[str]] = defaultdict(list)
    for participant in participants:
        grouped[str(targets[participant])].append(participant)
    fold_members: list[set[str]] = [set() for _ in range(folds)]
    rng = random.Random(seed)
    for target in sorted(grouped):
        members = grouped[target][:]
        rng.shuffle(members)
        for index, participant in enumerate(members):
            fold_members[index % folds].add(participant)
    output = []
    for members in fold_members:
        test = [index for index, row in enumerate(rows) if row["participant_id"] in members]
        test_set = set(test)
        train = [index for index in range(len(rows)) if index not in test_set]
        output.append({"train": train, "test": test})
    return output


def participant_targets(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, Any] = {}
    for row in rows:
        grouped.setdefault(row["participant_id"], row["target"])
    return grouped


def participant_holdout(
    rows: list[dict[str, Any]],
    *,
    val_fraction: float = 0.15,
    test_fraction: float = 0.2,
    seed: int = 33,
) -> dict[str, list[int]]:
    """Assign every scan of each participant to exactly one holdout split."""
    participants = sorted({row["participant_id"] for row in rows})
    if len(participants) < 3:
        raise ValueError("participant-disjoint validation requires at least three participants")
    shuffled = participants[:]
    random.Random(seed).shuffle(shuffled)
    test_count = max(1, round(len(shuffled) * test_fraction))
    val_count = max(1, round(len(shuffled) * val_fraction))
    if test_count + val_count >= len(shuffled):
        test_count = 1
        val_count = 1
    assignments = {
        "test": set(shuffled[:test_count]),
        "val": set(shuffled[test_count : test_count + val_count]),
    }
    assignments["train"] = set(shuffled[test_count + val_count :])
    output: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for index, row in enumerate(rows):
        for split, members in assignments.items():
            if row["participant_id"] in members:
                output[split].append(index)
                break
    return output


def train_validation_split(
    rows: list[dict[str, Any]], *, val_fraction: float = 0.15, seed: int = 33
) -> dict[str, list[int]]:
    """Participant-disjoint train/validation split without a test partition."""
    participants = sorted({row["participant_id"] for row in rows})
    if len(participants) < 2:
        return {"train": list(range(len(rows))), "val": list(range(len(rows)))}
    shuffled = participants[:]
    random.Random(seed).shuffle(shuffled)
    val_count = max(1, round(len(shuffled) * val_fraction))
    val_members = set(shuffled[:val_count])
    output: dict[str, list[int]] = {"train": [], "val": []}
    for index, row in enumerate(rows):
        output["val" if row["participant_id"] in val_members else "train"].append(index)
    return output


def participant_folds(
    rows: list[dict[str, Any]], *, folds: int = 5, seed: int = 33
) -> list[dict[str, list[int]]]:
    """Deterministic participant-disjoint round-robin folds."""
    participants = sorted({row["participant_id"] for row in rows})
    if len(participants) < folds:
        raise ValueError(f"only {len(participants)} participants for {folds} folds")
    shuffled = participants[:]
    random.Random(seed).shuffle(shuffled)
    fold_participants = [set(shuffled[index::folds]) for index in range(folds)]
    output = []
    for members in fold_participants:
        test = [index for index, row in enumerate(rows) if row["participant_id"] in members]
        train = [index for index in range(len(rows)) if index not in set(test)]
        output.append({"train": train, "test": test})
    return output


def rows_subset(rows: list[dict[str, Any]], indices: list[int]) -> list[dict[str, Any]]:
    return [rows[index] for index in indices]


def covariate_normalization(
    rows: list[dict[str, Any]], names: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    if not rows or not names:
        return np.zeros(len(names), dtype=np.float32), np.ones(len(names), dtype=np.float32)
    matrix = np.stack([covariate_vector(row, names) for row in rows])
    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0)
    std[std < 1e-6] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)
