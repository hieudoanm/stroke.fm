from stroke_ai.pipeline.shards import build_shards, select_input_files


def record() -> dict:
    return {
        "dataset_id": "ds000001",
        "snapshot_tag": "1.0.0",
        "name": "example",
        "files": [
            {
                "path": "sub-01/func/sub-01_task-rest_bold.nii.gz",
                "size": 100,
                "urls": ["https://example/raw"],
                "kind": "raw_bold",
                "entities": {"subject": "01"},
            },
            {
                "path": "derivatives/x/sub-01_task-rest_space-fsLR_bold.dtseries.nii",
                "size": 200,
                "urls": ["https://example/cifti"],
                "kind": "cifti_fslr_bold",
                "entities": {"subject": "01"},
            },
        ],
    }


def test_select_input_prefers_fslr_cifti() -> None:
    selected = select_input_files(record())
    assert len(selected) == 1
    assert selected[0]["kind"] == "cifti_fslr_bold"


def test_raw_fallback() -> None:
    row = record()
    row["files"] = row["files"][:1]
    selected = select_input_files(row, include_raw_fallback=True)
    assert selected[0]["kind"] == "raw_bold"


def test_build_shards_is_deterministic_and_size_bounded() -> None:
    row = record()
    row["files"] = row["files"][:1]
    plan = build_shards([row], shard_bytes=50)
    assert plan["shard_count"] == 1
    assert plan["entry_count"] == 1
    assert plan["total_bytes"] == 100
    assert plan == build_shards([row], shard_bytes=50)
