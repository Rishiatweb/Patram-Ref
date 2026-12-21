#!/usr/bin/env bash
# Regenerate the lockfile for the GPU machine (Linux x86_64, Python 3.12). Run after any
# dependency change in pyproject.toml or constraints.txt, and commit the result. CI fails
# when the lockfile is out of date.
set -euo pipefail
cd "$(dirname "$0")/.."
uv pip compile pyproject.toml \
  --extra benchmarks --extra retrieval --extra serve --extra baselines --extra translate --extra demo --extra dev \
  -c requirements/constraints.txt \
  --python-version 3.12 --python-platform x86_64-manylinux_2_28 \
  --no-header --quiet -o requirements/gpu-linux-py312.txt "$@"
