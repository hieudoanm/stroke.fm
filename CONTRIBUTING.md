# Contributing to stroke.fm

Thanks for your interest! stroke.fm builds a stroke-aware brain foundation
model from public fMRI — keep changes focused, reproducible, and careful
about data boundaries.

## Development setup

```bash
git clone https://github.com/hieudoanm/stroke.fm
cd stroke.fm

# Pipeline (Python, uv)
uv sync --locked --project packages/pipelines/stroke --extra dev --extra data
uv run --no-sync --project packages/pipelines/stroke pytest packages/pipelines/stroke/tests -q

# Model (Python, uv)
uv sync --locked --project packages/libs/model --extra dev --extra data
uv run --no-sync --project packages/libs/model pytest packages/libs/model/tests -q

# Landing site
pnpm install
pnpm --filter @stroke-fm/landing dev    # or run lint/typecheck/test/build
```

A one-step model smoke run:

```bash
uv run --no-sync --project packages/libs/model python -m stroke_model.train \
  --synthetic --epochs 1 --limit-steps 1 --batch-size 2 \
  --output-root runs/smoke --model-config smoke
```

## Ground rules

- **uv only** — two independent projects (`packages/pipelines/stroke`,
  `packages/libs/model`); run commands with `--project <dir>` or from that
  directory.
- **Data boundaries** — do not download imaging data or run fMRIPrep/training
  locally. Metadata-only catalogue smoke tests and tiny synthetic CPU
  training are acceptable; production runs belong on the self-hosted
  `large-storage`/`gpu` runners via `make run 1..6` (use `DRY_RUN=1` when
  validating).
- **Ruff** must stay clean over both Python source/test trees;
  `actionlint .github/workflows/*.yml` for workflow changes.
- **Landing**: `pnpm lint`, `pnpm typecheck`, `pnpm test`, `pnpm build` must
  pass; `output: "export"` stays.
- **Honesty in copy** — no claims of validated stroke prediction until the
  validation pipeline has actually produced them; document gaps explicitly.
- **Commits**: Conventional Commits (`feat:`, `fix:`, `docs:`, …) — enforced
  by commitlint via Husky. The primary branch is `master`.

## Pull requests

1. Fork and branch from `master`.
2. Run the validation commands above.
3. Open a PR with a clear Conventional Commit-style title and a short
   explanation of the _why_.

## Reporting issues

Use the [issue tracker](https://github.com/hieudoanm/stroke.fm/issues). For
pipeline bugs, include the workflow number and the exact command or dispatch
you ran.
