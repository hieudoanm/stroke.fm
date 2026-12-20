import pytest

from stroke_ai.openneuro.registry import read_dataset_allowlist, write_dataset_registry


def test_write_and_read_dataset_registry(tmp_path) -> None:
    output = tmp_path / "openneuro_fmri.yaml"
    records = [
        {"dataset_id": "ds000002", "name": "Second # dataset", "has_fmri": True},
        {"dataset_id": "ds000001", "name": "First dataset", "has_fmri": True},
        {"dataset_id": "ds000003", "name": "Structural only", "has_fmri": False},
        {"dataset_id": "ds000004", "name": "Broken", "has_fmri": True, "error": "timeout"},
    ]
    path, count = write_dataset_registry(records, output)
    assert path == output
    assert count == 2
    assert read_dataset_allowlist(output) == ["ds000001", "ds000002"]
    text = output.read_text()
    assert "ds000002 # Second  dataset" in text
    assert "ds000003" not in text
    assert "ds000004" not in text


def test_read_dataset_allowlist_rejects_invalid_ids(tmp_path) -> None:
    output = tmp_path / "registry.yaml"
    output.write_text("dataset_allowlist:\n  - invalid\n")
    with pytest.raises(ValueError, match="invalid OpenNeuro dataset ID"):
        read_dataset_allowlist(output)
