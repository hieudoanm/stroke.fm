from stroke_ai.openneuro.catalog import catalog_datasets, summarize_records


class FakeClient:
    def dataset(self, dataset_id: str):
        return {
            "id": dataset_id,
            "name": "Example",
            "created": "2020-01-01",
            "public": True,
            "metadata": {"modalities": ["mri"]},
            "latestSnapshot": {
                "tag": "1.0.0",
                "summary": {
                    "modalities": ["mri"],
                    "subjects": ["01"],
                    "sessions": [],
                    "tasks": ["rest"],
                    "totalFiles": 2,
                    "size": 30,
                },
            },
        }

    def snapshot_files(self, dataset_id: str, tag: str):
        return [
            {
                "id": "x",
                "filename": "sub-01/func/sub-01_task-rest_bold.nii.gz",
                "size": 30,
                "directory": False,
                "annexed": True,
                "urls": ["https://example.invalid/file"],
            }
        ]


def test_catalog_dataset_with_fake_client() -> None:
    records = catalog_datasets(
        FakeClient(), dataset_ids=["ds000001"], include_files=True, workers=1
    )
    assert len(records) == 1
    assert records[0]["has_fmri"] is True
    assert records[0]["functional_inventory"]["counts"]["raw_bold"] == 1
    summary = summarize_records(records)
    assert summary["fmri_dataset_count"] == 1
    assert summary["subject_count_in_fmri_datasets"] == 1


def test_catalog_dataset_ids_respect_max_datasets() -> None:
    records = catalog_datasets(
        FakeClient(),
        dataset_ids=["ds000001", "ds000002"],
        max_datasets=1,
        include_files=True,
        workers=1,
    )
    assert [record["dataset_id"] for record in records] == ["ds000001"]


def test_datasets_needing_fmriprep() -> None:
    from stroke_ai.openneuro.catalog import datasets_needing_fmriprep

    records = [
        {
            "dataset_id": "ds_raw",
            "functional_inventory": {"counts": {"raw_bold": 1}},
        },
        {
            "dataset_id": "ds_cifti",
            "functional_inventory": {"counts": {"raw_bold": 1, "cifti_fslr_bold": 1}},
        },
        {
            "dataset_id": "ds_error",
            "error": "x",
            "functional_inventory": {"counts": {"raw_bold": 1}},
        },
    ]
    assert datasets_needing_fmriprep(records) == ["ds_raw"]
    assert datasets_needing_fmriprep(records, include_existing_cifti=True) == [
        "ds_cifti",
        "ds_raw",
    ]


def test_production_dry_run(tmp_path) -> None:
    from stroke_ai.pipeline.production import process_dataset_fmriprep

    class Client:
        def dataset(self, dataset_id):
            return {"latestSnapshot": {"tag": "1.0.0"}}

    result = process_dataset_fmriprep(
        Client(),
        "ds000001",
        storage_root=tmp_path,
        license_file=tmp_path / "license.txt",
        dry_run=True,
    )
    assert result["status"] == "planned"
    assert result["snapshot_tag"] == "1.0.0"
    assert "--cifti-output" in result["docker_command"]
