# Agent notes

- `stroke.fm` is a monorepo combining the former `stroke.ai` pipeline and `stroke.model` model repositories.
- The data pipeline (`stroke-fm-pipeline` uv distribution: `src/stroke_ai`, `tests/`, `configs/`, `pyproject.toml`, `uv.lock`) lives in `packages/pipelines/stroke`.
- The model package (`stroke-fm-model` uv distribution: `src/stroke_model`, `tests/`, `configs/`, `pyproject.toml`, `uv.lock`) lives in `packages/libs/model`.
- The unified pipeline/model/download site lives in `packages/landing`.
- Do not download imaging data or run fMRIPrep/training locally. Metadata-only catalogue smoke tests and tiny synthetic CPU training are acceptable.
- Always use uv for Python environments and commands:
  - pipeline: `uv sync --locked --project packages/pipelines/stroke --extra dev --extra data`
  - model: `uv sync --locked --project packages/libs/model --extra dev --extra data`
- Validate pipeline Python with `uv run --no-sync --project packages/pipelines/stroke pytest packages/pipelines/stroke/tests -q`.
- Validate model Python with `uv run --no-sync --project packages/libs/model pytest packages/libs/model/tests -q`.
- Validate style with ruff over both package source/test trees.
- Validate workflows with `actionlint .github/workflows/*.yml`.
- The primary branch is `master`.
- Validate the landing page in `packages/landing` with `pnpm run lint`, `pnpm run typecheck`, `pnpm run test`, and `pnpm run build`.
- Production data paths belong on self-hosted GitHub Actions runners labeled `self-hosted,linux,x64,large-storage` (plus `gpu` for training/validation).
- The root `Makefile` dispatches numbered pipeline workflows with `make run 1` through `make run 6`; use `DRY_RUN=1` when validating changes to avoid triggering GitHub Actions.
- A one-step model smoke command is `uv run --no-sync --project packages/libs/model python -m stroke_model.train --synthetic --epochs 1 --limit-steps 1 --batch-size 2 --output-root runs/smoke --model-config smoke`.
