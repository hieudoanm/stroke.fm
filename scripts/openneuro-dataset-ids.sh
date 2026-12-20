#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/.." && pwd)"
config="$repo_root/packages/pipelines/stroke/configs/catalog/openneuro_fmri.yaml"

python3 - "$config" <<'PY'
import pathlib
import re
import sys

text = pathlib.Path(sys.argv[1]).read_text()
match = re.search(
    r'^dataset_allowlist:\s*\n((?:[ \t]+-[ \t]*[^\s#]+[ \t]*(?:#.*)?\n?)+)',
    text,
    re.MULTILINE,
)
if not match:
    raise SystemExit('dataset_allowlist must be a block list in openneuro_fmri.yaml')

ids = []
for line in match.group(1).splitlines():
    value = line.split('-', 1)[1].split('#', 1)[0].strip().strip('"\'')
    if not re.fullmatch(r'ds\d{6}', value):
        raise SystemExit(f'invalid OpenNeuro dataset ID in registry: {value}')
    ids.append(value)

if not ids:
    raise SystemExit('dataset_allowlist must contain at least one dataset ID')
print(','.join(ids))
PY
