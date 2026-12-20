# 01 — Requirements

## Functional requirements

### Pipeline (`packages/pipelines/stroke`)

- **FR-1** `stroke-fm-pipeline catalog` — paginate the OpenNeuro GraphQL API (`modality=MRI`), fetch
  recursive file trees concurrently, classify functional files, and emit JSONL plus summary.
- **FR-2** `stroke-fm-pipeline inspect-dataset` / `summarize` — inspect one record or aggregate a catalogue.
- **FR-3** `stroke-fm-pipeline plan` — build deterministic, size-bounded shard plans.
- **FR-4** `stroke-fm-pipeline download` / `download-dataset` — resumable public-snapshot downloads.
- **FR-5** `stroke-fm-pipeline tensorize-directory` — normalize/resample fsLR CIFTI into fixed windows.
- **FR-6** `stroke-fm-pipeline fmriprep-command` — render auditable Docker commands targeting fsLR 91k.
- **FR-7** `stroke-fm-pipeline production-preprocess` — download, preprocess, tensorize, and report status.
- **FR-8** `stroke-fm-pipeline train-command` — render the local monorepo `torchrun` invocation.
- **FR-9** `stroke-fm-pipeline update-registry` — refresh the fixed qualifying OpenNeuro registry using
  metadata only.

### Model (`packages/libs/model`)

- **FR-10** `stroke-fm-train` — train the masked spatiotemporal transformer with synthetic,
  single-process, or `torchrun` distributed execution.
- **FR-11** `stroke-fm-cohort` — join BIDS `participants.tsv`, tensor sidecars, and lesion-mask
  summaries into experiment manifests.
- **FR-12** `stroke-fm-finetune` — perform supervised regression/classification fine-tuning with
  participant-disjoint holdout or outer participant-grouped k-fold validation.
- **FR-13** `stroke-fm-case-study` — score repeated-session `ds004498` tensors as a longitudinal
  case study without presenting it as participant-independent validation.
- **FR-14** outcome heads must accept covariates, including tabular clinical fields and lesion-mask
  volume/presence/count/affine-centre summaries.

### Automation and distribution

- **FR-15** workflows `01`–`06` must be manually dispatchable, use concurrency cancellation, and
  expose inputs exactly matching the root `Makefile` wrappers.
- **FR-16** smoke modes must run on hosted runners without imaging downloads; production modes must
  require self-hosted large-storage/GPU runners.
- **FR-17** the landing page must combine pipeline explanation, honest checkpoint status, source
  download links, workflow status badges, and dataset-scope information.

## Non-functional requirements

- **NFR-1** no imaging downloads or heavy preprocessing in local development or unit tests.
- **NFR-2** metadata operations must be deterministic for identical inputs.
- **NFR-3** participant identity must never cross train/validation/test boundaries.
- **NFR-4** artifacts must include enough provenance to identify dataset, participant, session,
  task, run, config, checkpoint, validation split, and software version.
- **NFR-5** secrets and licenses must live only in GitHub Actions secrets.
- **NFR-6** public claims must distinguish broad pretraining, stroke-specific validation, and
  case-study evidence.
