# 00 — Overview

Product vision and scope for `stroke.fm`.

- **What it is:** a monorepo for public-fMRI corpus infrastructure, masked spatiotemporal
  foundation-model pretraining, participant-disjoint stroke-cohort validation/fine-tuning, and
  honest model-artifact distribution.
- **Why it exists:** foundation-model pretraining needs broad, consistently preprocessed fMRI;
  stroke relevance then requires separate labeled cohorts, leakage controls, lesion covariates,
  and clinical-outcome metrics. Combining pipeline and model code prevents interface drift.
- **What it is not:** a clinical diagnostic product, a released pretrained checkpoint, or proof
  that broad OpenNeuro pretraining is itself stroke validation.
- **Surfaces:** `stroke-fm-pipeline` CLI (`packages/pipelines/stroke`), `stroke-fm-*` training/validation CLIs
  (`packages/libs/model`), six numbered GitHub Actions workflows, `scripts/pipeline/01–06` dispatch
  wrappers, a unified one-page Next.js landing site, and canonical branding assets.

## Data position

The fixed pretraining registry contains 960 qualifying OpenNeuro fMRI datasets. The explicit
stroke-relevant cohorts are `ds003999`, `ds004884`, and `ds004498`; only the first two currently
support participant-disjoint supervised validation. `ds004498` is a repeated-session,
single-participant longitudinal case study.
