import numpy as np

from stroke_model.evaluation import (
    aggregate_classification,
    aggregate_regression,
    binary_auroc,
    classification_metrics,
    regression_metrics,
)


def test_regression_metrics_exact_prediction():
    metrics = regression_metrics(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))
    assert metrics["mae"] == 0.0
    assert metrics["rmse"] == 0.0
    assert metrics["r2"] == 1.0


def test_binary_auroc_perfect_and_uninformative():
    assert binary_auroc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert binary_auroc(np.array([0, 1]), np.array([0.5, 0.5])) == 0.5


def test_classification_metrics_balanced_accuracy():
    metrics = classification_metrics(
        np.array([0, 0, 1, 1]),
        np.array([[0.9, 0.1], [0.8, 0.2], [0.3, 0.7], [0.6, 0.4]]),
        ["mild", "severe"],
    )
    assert metrics["accuracy"] == 0.75
    assert metrics["balanced_accuracy"] == 0.75
    assert metrics["confusion_matrix"] == [[2, 0], [1, 1]]


def test_scan_aggregation_averages_windows():
    records = [
        {"scan_index": 0, "participant_id": "sub-01", "target": 2.0, "prediction": 1.0},
        {"scan_index": 0, "participant_id": "sub-01", "target": 2.0, "prediction": 3.0},
    ]
    targets, predictions, rows = aggregate_regression(records)
    assert targets.tolist() == [2.0]
    assert predictions.tolist() == [2.0]
    assert rows[0]["window_count"] == 2

    class_records = [
        {
            "scan_index": 0,
            "participant_id": "sub-01",
            "target": 1,
            "probabilities": np.array([0.2, 0.8]),
        },
        {
            "scan_index": 0,
            "participant_id": "sub-01",
            "target": 1,
            "probabilities": np.array([0.4, 0.6]),
        },
    ]
    targets, probabilities, rows = aggregate_classification(class_records)
    assert targets.tolist() == [1]
    assert probabilities.shape == (1, 2)
    assert rows[0]["prediction"] == 1
