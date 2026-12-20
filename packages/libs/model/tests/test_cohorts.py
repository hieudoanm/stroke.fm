import json
from pathlib import Path

import nibabel as nib
import numpy as np

from stroke_model.cohorts import build_manifest, load_experiment_config

CONFIGS = Path(__file__).parents[1] / "configs" / "finetune"


def write_scan(root, dataset, subject="sub-01", session="pre"):
    scan_dir = root / dataset
    scan_dir.mkdir(parents=True, exist_ok=True)
    tensor = scan_dir / f"{subject}_ses-{session}_task-rest_bold.npz"
    np.savez_compressed(tensor, windows=np.zeros((2, 8, 4), dtype=np.float32))
    sidecar = tensor.with_suffix(".json")
    sidecar.write_text(
        json.dumps(
            {
                "dataset_id": dataset,
                "subject": subject.removeprefix("sub-"),
                "session": session,
                "task": "rest",
                "run": "1",
            }
        )
    )
    return tensor


def test_build_manifest_joins_participants_tensors_and_lesions(tmp_path):
    dataset = "ds003999"
    bids = tmp_path / "bids" / dataset
    bids.mkdir(parents=True)
    (bids / "participants.tsv").write_text(
        "participant_id\tsex\ttime_after_stroke\tpre_score\tpost_score\themisphere\n"
        "sub-01\tF\t100\t10\t6\tL\n"
        "sub-02\tM\t120\t12\t8\tR\n"
    )
    mask = np.zeros((2, 2, 2), dtype=np.uint8)
    mask[0, 0, 0] = 1
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    mask_path = bids / "sub-01" / "ses-pre" / "anat" / "sub-01_ses-pre_T1w_label-lesion_roi.nii.gz"
    mask_path.parent.mkdir(parents=True)
    nib.save(nib.Nifti1Image(mask, affine), mask_path)

    tensor_root = tmp_path / "tensors"
    write_scan(tensor_root, dataset)
    config = load_experiment_config(CONFIGS / "ds003999-improvement.json")
    manifest = build_manifest(config=config, bids_dataset_root=bids, tensor_root=tensor_root)

    assert manifest["scan_count"] == 1
    assert manifest["participant_count"] == 1
    row = manifest["rows"][0]
    assert row["target"] == 4.0
    assert row["covariates"]["pre_score"] == 10.0
    assert row["covariates"]["hemisphere=L"] == 1.0
    assert row["covariates"]["lesion_mask_present"] == 1.0
    assert row["covariates"]["lesion_volume_ml"] == 0.008


def test_build_manifest_filters_session(tmp_path):
    dataset = "ds003999"
    bids = tmp_path / "bids" / dataset
    bids.mkdir(parents=True)
    (bids / "participants.tsv").write_text(
        "participant_id\tsex\ttime_after_stroke\tpre_score\tpost_score\nsub-01\tF\t100\t10\t6\n"
    )
    tensor_root = tmp_path / "tensors"
    write_scan(tensor_root, dataset, session="post")
    config = load_experiment_config(CONFIGS / "ds003999-post-score.json")
    manifest = build_manifest(config=config, bids_dataset_root=bids, tensor_root=tensor_root)
    assert manifest["scan_count"] == 0
    assert manifest["dropped"]["filtered"] == 1


def test_wab_type_none_is_a_valid_class_not_missing(tmp_path):
    dataset = "ds004884"
    bids = tmp_path / "bids" / dataset
    bids.mkdir(parents=True)
    (bids / "participants.tsv").write_text(
        "participant_id\tsex\tage_at_stroke\trace\twab_days\twab_aq\twab_type\n"
        "sub-01\tF\t50\twhite\t100\t88.2\tNone\n"
        "sub-02\tM\t60\twhite\t120\t70.1\tBroca\n"
        "sub-03\tF\t55\twhite\t110\t80.0\tn/a\n"
    )
    tensor_root = tmp_path / "tensors"
    write_scan(tensor_root, dataset, subject="sub-01", session="rest")
    write_scan(tensor_root, dataset, subject="sub-02", session="rest")
    write_scan(tensor_root, dataset, subject="sub-03", session="rest")
    config = load_experiment_config(CONFIGS / "ds004884-wab-type.json")
    manifest = build_manifest(config=config, bids_dataset_root=bids, tensor_root=tensor_root)
    assert manifest["scan_count"] == 2
    assert sorted(row["target"] for row in manifest["rows"]) == ["Broca", "None"]
    assert manifest["dropped"]["missing_target"] == 1
