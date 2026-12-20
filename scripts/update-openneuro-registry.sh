#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/.." && pwd)"

cd "$repo_root"
uv run --no-sync --project packages/pipelines/stroke stroke-fm-pipeline update-registry \
  --output packages/pipelines/stroke/configs/catalog/openneuro_fmri.yaml \
  "$@"
