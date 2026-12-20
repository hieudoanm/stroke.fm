import numpy as np

from stroke_model.finetune_data import (
    covariate_normalization,
    covariate_vector,
    participant_folds,
    participant_holdout,
    rows_subset,
    stratified_participant_folds,
    stratified_participant_holdout,
    stratified_train_validation_split,
)


def rows():
    return [
        {
            "participant_id": f"sub-{index:02d}",
            "target": float(index),
            "covariates": {"age": float(40 + index), "sex=F": float(index % 2)},
        }
        for index in range(10)
    ]


def test_covariate_vector_and_normalization():
    data = rows()
    names = ["age", "sex=F", "missing"]
    vector = covariate_vector(data[0], names)
    assert vector.tolist() == [40.0, 0.0, 0.0]
    mean, std = covariate_normalization(data, names)
    assert mean.shape == (3,)
    assert std.shape == (3,)
    assert np.all(std > 0)


def test_participant_holdout_is_disjoint_and_complete():
    data = rows() + rows()  # repeated scans per participant
    splits = participant_holdout(data, val_fraction=0.2, test_fraction=0.2, seed=1)
    assert sum(len(indices) for indices in splits.values()) == len(data)
    participant_sets = {
        split: {data[index]["participant_id"] for index in indices}
        for split, indices in splits.items()
    }
    assert not participant_sets["train"] & participant_sets["val"]
    assert not participant_sets["train"] & participant_sets["test"]
    assert not participant_sets["val"] & participant_sets["test"]


def test_participant_folds_are_disjoint():
    data = rows()
    folds = participant_folds(data, folds=5, seed=1)
    assert len(folds) == 5
    test_indices = [index for fold in folds for index in fold["test"]]
    assert sorted(test_indices) == list(range(len(data)))
    assert len(test_indices) == len(set(test_indices))
    subset = rows_subset(data, folds[0]["train"])
    assert len(subset) == len(folds[0]["train"])


def classification_rows():
    data = []
    targets = ["anomic"] * 6 + ["broca"] * 4 + ["none"] * 3 + ["global"] * 2
    for index, target in enumerate(targets):
        row = {
            "participant_id": f"sub-{index:02d}",
            "target": target,
            "covariates": {"age": float(40 + index)},
        }
        data.extend([row, dict(row)])  # repeated windows/scans must stay together
    return data


def participant_sets(data, indices):
    return {
        split: {data[index]["participant_id"] for index in values}
        for split, values in indices.items()
    }


def test_stratified_participant_holdout_is_disjoint_deterministic():
    data = classification_rows()
    first = stratified_participant_holdout(data, val_fraction=0.2, test_fraction=0.2, seed=7)
    second = stratified_participant_holdout(data, val_fraction=0.2, test_fraction=0.2, seed=7)
    assert first == second
    assert sum(len(indices) for indices in first.values()) == len(data)
    sets = participant_sets(data, first)
    assert not sets["train"] & sets["val"]
    assert not sets["train"] & sets["test"]
    assert not sets["val"] & sets["test"]
    assert all(sets[split] for split in ("train", "val", "test"))


def test_stratified_folds_and_inner_validation_are_participant_disjoint():
    data = classification_rows()
    folds = stratified_participant_folds(data, folds=3, seed=7)
    assert len(folds) == 3
    test_indices = [index for fold in folds for index in fold["test"]]
    assert sorted(test_indices) == list(range(len(data)))
    assert len(test_indices) == len(set(test_indices))

    train_pool = rows_subset(data, folds[0]["train"])
    nested = stratified_train_validation_split(train_pool, val_fraction=0.2, seed=7)
    train_participants = {train_pool[index]["participant_id"] for index in nested["train"]}
    val_participants = {train_pool[index]["participant_id"] for index in nested["val"]}
    assert not train_participants & val_participants
    assert train_participants
    assert val_participants
