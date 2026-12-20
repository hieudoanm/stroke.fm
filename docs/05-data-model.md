# 05 — Data Model

Artifacts exchanged between pipeline, training, and validation stages. Normative schemas live in
`packages/pipelines/stroke/src/stroke_ai/` and `packages/libs/model/src/stroke_model/`.

## OpenNeuro catalog record (JSONL)

One compact JSON object per dataset, sorted by `dataset_id`, with a companion `.summary.json`.
Important fields include accession/id, name, snapshot tag, modality, file count, byte count, file
classifications, participants when exposed by metadata, and retrieval errors.

## Tensor archive (`.npz`)

Required array:

- `windows`: float32 array shaped `(n_windows, channels, timepoints)`, normally
  `(n, 91282, 16)` for production fsLR data.

The preprocessing writer may include validity/provenance arrays. Model code treats each window as a
training example for self-supervised learning but groups windows by scan for supervised evaluation.

## Tensor sidecar (`.json`)

One JSON sidecar per tensor archive, normally sharing the archive basename. Important fields:

```json
{
  "dataset_id": "ds003999",
  "subject": "01",
  "session": "pre",
  "task": "rest",
  "run": "1"
}
```

Missing entities may be inferred from BIDS-style filename entities when possible.

## Foundation checkpoint (`.pt` / `.json`)

The checkpoint contains:

- exact serialized `StrokeModelConfig`;
- model state dict;
- epoch/step;
- optional optimizer state and metrics;
- parameter summary.

The adjacent `.json` metadata excludes large state tensors so artifact consumers can inspect config
and provenance without loading the checkpoint.

## Cohort manifest

`stroke-fm-cohort` writes one manifest per experiment:

```json
{
  "experiment": "ds004884-wab-aq",
  "dataset_id": "ds004884",
  "task_type": "regression",
  "target": { "field": "wab_aq" },
  "label_names": [],
  "covariate_names": ["age", "sex=F", "lesion_volume_ml"],
  "scan_count": 0,
  "participant_count": 0,
  "rows": []
}
```

Each row represents one scan and includes:

- `participant_id`, `session`, `task`, `run`;
- `tensor_path`;
- numeric `target` for regression or integer class index for classification;
- `covariates`, a flat numeric dictionary after deterministic categorical expansion;
- optional lesion summary covariates.

## Lesion covariates

Lesion masks are summarized, not consumed as spatial images:

- `lesion_mask_present`;
- `lesion_mask_count`;
- `lesion_volume_ml` (voxel count times absolute affine voxel-volume determinant / 1000);
- `lesion_center_x/y/z_mm` in the mask image affine coordinate space (typically millimetres).

This is a deliberate first-pass covariate representation. It is not spatially normalized
lesion-conditioned modeling.

## Fine-tuning metrics

`stroke-fm-finetune` writes:

- `metrics.json` — config, split participant IDs, scan counts, history, validation/test metrics;
- `test-predictions.csv` — scan-level participant/target/prediction rows;
- `covariate-normalization.json` — train-only mean/std for each covariate;
- `finetuned.pt` — best-validation supervised model state and metadata.

Regression metrics include MAE, RMSE, and R². Classification metrics include accuracy, balanced
accuracy, macro-F1, binary AUROC when valid, label names, and confusion matrix.

## Case-study outputs

`stroke-fm-case-study` writes:

- `scan-metrics.csv` — per-scan reconstruction loss and window count;
- `embeddings.npz` — mean embeddings keyed by sanitized participant/session/tensor name;
- `case-study-summary.json` — scan/participant/session counts, mean reconstruction loss, and the
  explicit warning that the output is not participant-independent validation.
