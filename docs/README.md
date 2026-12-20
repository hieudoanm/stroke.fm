# stroke.fm — Product Specification

Product strategy · functional requirements · architecture · data model · validation · delivery roadmap

> This document is the product-strategy source. The normative implementation set is
> [`00`–`12`](#normative-documents). Where this document and the numbered documents disagree on
> implementation detail, the numbered documents govern.

## Normative documents

| #   | Document                                                 | Governs                                                           |
| --- | -------------------------------------------------------- | ----------------------------------------------------------------- |
| 00  | [`00-overview.md`](00-overview.md)                       | Product vision and scope                                          |
| 01  | [`01-requirements.md`](01-requirements.md)               | Functional/non-functional requirements                            |
| 02  | [`02-features.md`](02-features.md)                       | User-visible behaviour                                            |
| 03  | [`03-user-stories.md`](03-user-stories.md)               | User goals and acceptance scenarios                               |
| 04  | [`04-architecture.md`](04-architecture.md)               | Monorepo layout, pipeline stages, orchestration                   |
| 05  | [`05-data-model.md`](05-data-model.md)                   | Catalogs, shards, tensors, checkpoints, cohort manifests, metrics |
| 06  | [`06-api-specification.md`](06-api-specification.md)     | CLIs, workflow dispatch inputs, `scripts/` wrappers               |
| 07  | [`07-ui-ux-design.md`](07-ui-ux-design.md)               | Unified landing page and operator-facing surfaces                 |
| 08  | [`08-tech-stack.md`](08-tech-stack.md)                   | Allowed technologies and dependency policy                        |
| 09  | [`09-testing-strategy.md`](09-testing-strategy.md)       | Test layers, fixtures, acceptance criteria                        |
| 10  | [`10-implementation-plan.md`](10-implementation-plan.md) | Delivered phases and operator-gated remaining work                |
| 11  | [`11-deployment.md`](11-deployment.md)                   | CI, self-hosted runners, GitHub Pages                             |
| 12  | [`12-operations.md`](12-operations.md)                   | Artifacts, object storage, secrets, security, rollback            |

## Product vision

`stroke.fm` is one monorepo for building, validating, and distributing a stroke-aware brain
foundation model from public fMRI. It inventories the fixed 960-dataset OpenNeuro registry,
selects datasets needing fMRIPrep fsLR CIFTI preprocessing, executes preprocessing on self-hosted
GitHub Actions runners, tensorizes results into windowed `.npz` shards, trains a masked
spatiotemporal transformer, and performs explicit participant-disjoint validation/fine-tuning on
stroke-relevant cohorts. Classification splits are class-stratified at participant level where
cohort size permits.

The repository merges the scope of the former `stroke.ai` pipeline repository and `stroke.model`
model repository. The user-facing repository, workflows, landing page, and release brand are
`stroke.fm`; Python import modules remain `stroke_ai` and `stroke_model` for stability, while distributions and CLIs use `stroke-fm` branding.

## Target users

| Persona        | Primary need                                      | Desired outcome                                 |
| -------------- | ------------------------------------------------- | ----------------------------------------------- |
| ML engineer    | Preprocessed fsLR CIFTI tensor corpus             | reproducible shard and training workflows       |
| Researcher     | Honest stroke-cohort validation                   | participant-disjoint metrics and provenance     |
| Model consumer | Know whether a checkpoint is safe to download/use | explicit release status and artifact provenance |
| Operator       | Run corpus-scale preprocessing reliably           | bounded self-hosted runner matrices + S3 sync   |
| Visitor        | Understand pipeline and model status              | unified `packages/landing` one-page site        |

## Scope and priorities

- **P0** — fixed OpenNeuro registry, cataloguing, deterministic shard plans, tensorization,
  fMRIPrep orchestration, masked autoencoder implementation, CI.
- **P1** — corpus-scale preprocessing, object-storage synchronization, foundation training,
  participant-disjoint fine-tuning and validation workflows.
- **P2** — validated checkpoint release, richer uncertainty reporting, external stroke cohorts.
- **Out of scope** — clinical deployment, diagnostic claims, derivative redistribution without
  license review, and treating the one-participant `ds004498` cohort as cohort-level validation.

## User journeys

### Journey A — smoke-test the merged pipeline

```bash
make run 1 DRY_RUN=1
make run 4 PREPROCESS_MODE=smoke DATASET_IDS=ds000001
make run 5 TRAIN_MODE=smoke EPOCHS=1
make run 6 FINETUNE_MODE=smoke
```

### Journey B — corpus-scale production run

1. `01-openneuro-catalog` refreshes the catalog artifacts.
2. `02-openneuro-production` or targeted `03-fmriprep-cifti` preprocesses raw BIDS datasets.
3. `04-preprocess-fmri` tensorizes datasets with suitable existing derivatives.
4. Tensor shards synchronize to `DATA_BUCKET_URI` object storage.
5. `05-train-foundation` trains the broad fMRI foundation model.
6. `06-stroke-finetune` validates/fine-tunes the stroke-relevant cohorts and runs the `ds004498`
   longitudinal case study.
7. Only then should a release checkpoint be considered.

## Application surface

| Surface                     | Purpose                                                                                                          |
| --------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| `packages/pipelines/stroke` | `stroke-fm-pipeline` distribution (`stroke_ai` import): OpenNeuro client, registry, downloads, fMRIPrep, tensors |
| `packages/libs/model`       | `stroke-fm-model` distribution (`stroke_model` import): transformer, pretraining, fine-tuning, validation        |
| `packages/landing`          | unified pipeline/model/download Next.js static-export site                                                       |
| `scripts/`                  | workflow dispatch helpers                                                                                        |
| `assets/`                   | canonical monochrome branding SVG→PNG pipeline                                                                   |
| `.github/workflows/`        | CI, landing CI/deploy, numbered pipeline workflows `01`–`06`                                                     |

## Current implementation status

Pipeline catalog/file classification, shard planning, resumable downloads, tensorization,
fMRIPrep orchestration, transformer pretraining, cohort manifest construction, supervised
fine-tuning, regression/classification metrics, longitudinal case-study scoring, workflow
dispatch wrappers, and unified landing site are implemented.

Not yet complete: real corpus training, real cohort validation, uncertainty analysis, external
validation, license review, and a validated public checkpoint release. Production runs are
operator-triggered.
