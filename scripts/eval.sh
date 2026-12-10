#!/usr/bin/env bash
# Terminal evaluation of a completed run (reads its frozen checkpoint).
# Usage: bash scripts/eval.sh <output-run-dir>
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
RUN="${1:?usage: eval.sh <output-run-dir>}"
exec python -m spikegcf.engine.trainer test --run "$RUN"
