# 08 — Tech Stack

Allowed technologies and dependency policy.

## Pipeline Python (`packages/pipelines/stroke`)

- Python ≥3.12 managed exclusively by `uv`; `uv.lock` committed.
- Stdlib GraphQL/download/client implementation for base operations.
- `data` extra: pinned `nibabel` and `numpy` for tensorization.
- `dev` extra: pinned `pytest` and `ruff`.
- Distribution/CLI name is `stroke-fm-pipeline`; import package remains `stroke_ai`.

## Model Python (`packages/libs/model`)

- Python ≥3.12 managed exclusively by `uv`; independent `uv.lock` committed.
- Pinned PyTorch/NumPy runtime; `data` extra adds nibabel for lesion masks.
- `dev` extra: pinned `pytest` and `ruff`.
- Distribution/CLI names use `stroke-fm-model` / `stroke-fm-*`; import package remains
  `stroke_model`.

## Frontend

- Next.js static export, React, TypeScript, Tailwind CSS, daisyUI.
- pnpm workspace with committed root `pnpm-lock.yaml`.
- Vitest/jsdom for component and SEO tests.
- Monochrome SVG branding rendered with `rsvg-convert`; favicon.ico rendered with ImageMagick when
  available.

## Automation

- GitHub Actions for CI, landing deployment, and pipeline orchestration.
- `astral-sh/setup-uv@v10.4.2` is the currently standardized workflow uv setup action.
- GitHub CLI (`gh`) for local/manual dispatch wrappers.
- Dockerized `nipreps/fmriprep` for production preprocessing.
- PyTorch `torchrun` for production distributed training.

## Dependency policy

- Commit lockfiles; use `--locked`/`--frozen-lockfile` in CI.
- Do not add heavyweight neuroimaging dependencies unless a pipeline stage truly requires them.
- Do not commit data-derived artifacts, caches, virtual environments, model checkpoints, or
  generated site output.
