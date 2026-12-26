# stroke.fm

Monorepo for building, validating, and distributing a stroke-aware brain foundation model from
functional MRI. It combines:

- the OpenNeuro/fMRIPrep data pipeline formerly in `stroke.ai` (`packages/pipelines/stroke`), and
- the masked spatiotemporal transformer formerly in `stroke.model` (`packages/libs/model`).

The repository is intentionally lightweight locally. Metadata scans and synthetic smoke tests are
safe; imaging downloads, fMRIPrep, corpus training, and cohort validation are delegated to GitHub
Actions runners.

## Screenshots

![stroke.fm — pipeline status, dataset registry, and model downloads](packages/landing/screenshots/00-home.png)

## Workflow status

| No. | Name                               | Description                                                                        | Status                                                                                                                                                                                                                                                         |
| --- | ---------------------------------- | ---------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 01  | OpenNeuro fMRI catalog             | Inventory the fixed dataset registry and build shard-plan artifacts.               | [![01 catalog](https://img.shields.io/github/actions/workflow/status/hieudoanm/stroke.fm/01-openneuro-catalog.yml?branch=master&style=flat&label=01%20catalog)](https://github.com/hieudoanm/stroke.fm/actions/workflows/01-openneuro-catalog.yml)             |
| 02  | OpenNeuro production preprocessing | Run corpus-scale preprocessing for registered or explicitly selected datasets.     | [![02 production](https://img.shields.io/github/actions/workflow/status/hieudoanm/stroke.fm/02-openneuro-production.yml?branch=master&style=flat&label=02%20production)](https://github.com/hieudoanm/stroke.fm/actions/workflows/02-openneuro-production.yml) |
| 03  | fMRIPrep fsLR CIFTI                | Run targeted complete-BIDS fMRIPrep for registered or explicitly listed datasets.  | [![03 fMRIPrep](https://img.shields.io/github/actions/workflow/status/hieudoanm/stroke.fm/03-fmriprep-cifti.yml?branch=master&style=flat&label=03%20fMRIPrep)](https://github.com/hieudoanm/stroke.fm/actions/workflows/03-fmriprep-cifti.yml)                 |
| 04  | Preprocess fMRI shards             | Tensorize already-available derivative inputs into fixed-length shards.            | [![04 preprocess](https://img.shields.io/github/actions/workflow/status/hieudoanm/stroke.fm/04-preprocess-fmri.yml?branch=master&style=flat&label=04%20preprocess)](https://github.com/hieudoanm/stroke.fm/actions/workflows/04-preprocess-fmri.yml)           |
| 05  | Train stroke foundation model      | Run smoke or production masked-reconstruction training over the tensor corpus.     | [![05 train](https://img.shields.io/github/actions/workflow/status/hieudoanm/stroke.fm/05-train-foundation.yml?branch=master&style=flat&label=05%20train)](https://github.com/hieudoanm/stroke.fm/actions/workflows/05-train-foundation.yml)                   |
| 06  | Validate and fine-tune stroke data | Build cohort manifests and run participant-disjoint stroke validation/fine-tuning. | [![06 validate](https://img.shields.io/github/actions/workflow/status/hieudoanm/stroke.fm/06-stroke-finetune.yml?branch=master&style=flat&label=06%20validate)](https://github.com/hieudoanm/stroke.fm/actions/workflows/06-stroke-finetune.yml)               |

## Repository layout

| Path                        | Contents                                                                                                                                |
| --------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| `packages/pipelines/stroke` | `stroke-fm-pipeline` Python distribution (`stroke_ai` import package): OpenNeuro catalogue, registry, download, fMRIPrep, tensorization |
| `packages/libs/model`       | `stroke-fm-model` Python distribution (`stroke_model` import package): foundation model, fine-tuning, validation, case-study code       |
| `packages/landing`          | Unified one-page pipeline/model/download site deployed to GitHub Pages                                                                  |
| `.github/workflows`         | CI, landing deployment, and numbered pipeline workflows `01`–`06`                                                                       |
| `scripts/pipeline`          | GitHub CLI dispatch wrappers for the numbered workflows                                                                                 |
| `docs/`                     | Architecture, operational, data, and testing documentation                                                                              |
| `assets/`                   | Monochrome stroke.fm branding and generated social/landing images                                                                       |

The Python import modules remain `stroke_ai` and `stroke_model` to avoid unnecessary code churn,
while distributions and CLIs use the user-facing `stroke-fm` brand.

## Data scope

The fixed pretraining registry at
[`packages/pipelines/stroke/configs/catalog/openneuro_fmri.yaml`](packages/pipelines/stroke/configs/catalog/openneuro_fmri.yaml)
contains **960 OpenNeuro fMRI datasets** covering approximately **44,002 participants**. It was
produced by a metadata-only scan of 1,214 public MRI dataset nodes. This registry is deliberately
broad: it is foundation-model pretraining data, not a claim that every dataset is stroke-specific.

The explicit stroke-relevant cohorts are:

| Dataset                                               | Use                                                                                                      |
| ----------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| [`ds003999`](https://openneuro.org/datasets/ds003999) | Pre/post post-stroke rehabilitation fMRI; regression targets `post_score` and improvement                |
| [`ds004884`](https://openneuro.org/datasets/ds004884) | Aphasia Recovery Cohort; WAB-AQ regression and WAB-type classification                                   |
| [`ds004498`](https://openneuro.org/datasets/ds004498) | Single-participant longitudinal perinatal-stroke case study only; not participant-independent validation |

`ds004498` currently has one participant (`sub-CIMT001`), so it is not used for supervised
participant-disjoint validation. Treating its sessions as independent participants would be
leakage-prone and misleading.

## Scientific design

1. **Broad self-supervised pretraining** — train the masked spatiotemporal transformer on fixed
   16-frame fMRI windows from the broad registry.
2. **Stroke-specific supervised adaptation** — fine-tune separate outcome heads for:
   - `ds003999-post-score`
   - `ds003999-improvement` (`pre_score - post_score`)
   - `ds004884-wab-aq`
   - `ds004884-wab-type`
3. **Participant-disjoint validation** — scans from one participant never cross train/validation/test
   boundaries. Holdout and participant-grouped k-fold modes are implemented; classification splits
   are class-stratified at participant level where cohort size permits.
4. **Lesion covariates first** — tabular lesion fields and lesion-mask summaries (volume, presence,
   count, affine-space centre) are passed to outcome heads. This is not yet true spatially normalized
   mask-conditioned modeling.
5. **Release gate** — pretrained checkpoints should only be published after corpus training,
   participant-disjoint validation, provenance review, and artifact inspection. No validated public
   checkpoint exists yet.

## Pipeline stages

1. `01-openneuro-catalog.yml` — inventory the fixed registry and produce catalogue/shard artifacts.
2. `02-openneuro-production.yml` — download complete BIDS datasets and run corpus-scale fMRIPrep.
3. `03-fmriprep-cifti.yml` — targeted fMRIPrep for explicit datasets, participants, or reruns.
4. `04-preprocess-fmri.yml` — tensorize datasets that already provide suitable derivatives.
5. `05-train-foundation.yml` — train the foundation model with smoke or production settings.
6. `06-stroke-finetune.yml` — build cohort manifests, validate/fine-tune supervised targets, and run
   the `ds004498` longitudinal case study.

Stages `02`–`04` are complementary rather than all mandatory for the same input. Use `02` for
corpus-scale raw-BIDS preprocessing, `03` for targeted fMRIPrep, and `04` where suitable derivatives
already exist.

## Dispatching workflows

Use the root `Makefile`; add `DRY_RUN=1` to print the GitHub CLI command without dispatching:

```bash
make run 1 DRY_RUN=1
make run 2 DATASET_IDS=ds000001 PRODUCTION_MAX_DATASETS=1 DRY_RUN=1
make run 3 DATASET_IDS=ds003999 DRY_RUN=1
make run 4 PREPROCESS_MODE=smoke DATASET_IDS=ds000001
make run 5 TRAIN_MODE=smoke EPOCHS=1
make run 6 FINETUNE_MODE=smoke DRY_RUN=1
```

Production fine-tuning example:

```bash
make run 6 \
  FINETUNE_MODE=production \
  EXPERIMENT=ds004884-wab-aq \
  VALIDATION_SCHEME=kfold \
  FOLDS=5 \
  WATCH=1
```

The wrappers default to `hieudoanm/stroke.fm` and the current local branch. Override with
`--repo owner/repository`, `--ref branch`, `STROKE_FM_REPO`, or `STROKE_FM_REF`.

## Local development

Pipeline package:

```bash
uv sync --locked --project packages/pipelines/stroke --extra dev --extra data
uv run --no-sync --project packages/pipelines/stroke pytest packages/pipelines/stroke/tests
uv run --no-sync --project packages/pipelines/stroke ruff check packages/pipelines/stroke/src packages/pipelines/stroke/tests
```

Model package:

```bash
uv sync --locked --project packages/libs/model --extra dev --extra data
uv run --no-sync --project packages/libs/model pytest packages/libs/model/tests
uv run --no-sync --project packages/libs/model ruff check packages/libs/model/src packages/libs/model/tests
```

Synthetic pretraining smoke test:

```bash
uv run --no-sync --project packages/libs/model python -m stroke_model.train \
  --synthetic --epochs 1 --limit-steps 1 --batch-size 2 \
  --output-root runs/smoke --model-config smoke
```

Synthetic supervised fine-tuning smoke tests:

```bash
uv run --no-sync --project packages/libs/model python -m stroke_model.finetune \
  --synthetic --task-type regression --epochs 1 --limit-steps 1 \
  --batch-size 4 --output-root runs/finetune-regression --model-config smoke --cpu

uv run --no-sync --project packages/libs/model python -m stroke_model.finetune \
  --synthetic --task-type classification --epochs 1 --limit-steps 1 \
  --batch-size 4 --output-root runs/finetune-classification --model-config smoke --cpu
```

Landing site:

```bash
pnpm install
pnpm --filter @stroke.fm/landing run lint
pnpm --filter @stroke.fm/landing run typecheck
pnpm --filter @stroke.fm/landing run test
pnpm --filter @stroke.fm/landing run build
```

## Production requirements

GitHub-hosted runners cannot hold or train on the full corpus. Production jobs require self-hosted
runners labeled `self-hosted,linux,x64,large-storage`; training/validation jobs additionally require
`gpu`.

Configure before production use:

| Name                                                               | Kind     | Purpose                                       |
| ------------------------------------------------------------------ | -------- | --------------------------------------------- |
| `DATA_BUCKET_URI`                                                  | variable | optional object-store prefix                  |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION` | secrets  | only when using private S3-compatible storage |
| `FREESURFER_LICENSE_B64`                                           | secret   | required for fMRIPrep                         |

The discovered corpus inventory is roughly 93 TB before training tensors. Always start with a small
explicit dataset allowlist and inspect artifacts before scaling.

## Scientific cautions

- Review every dataset license before redistributing derivatives or weights.
- Broad OpenNeuro pretraining is not itself clinical stroke validation.
- Motion, censoring, confound handling, and harmonization can dominate model-size benefits.
- Lesion covariates are currently summaries, not spatially precise lesion-conditioned inputs.
- Small-cohort results require uncertainty reporting and external validation before clinical claims.
