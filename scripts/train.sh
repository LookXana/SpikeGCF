#!/usr/bin/env bash
# Train a SpikeGCF / MCN-SNN model from a JSON config.
# Usage: bash scripts/train.sh [config.json]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
CONFIG="${1:-configs/main/iemocap.json}"
exec python -m spikegcf.engine.trainer train --config "$CONFIG" "${@:2}"
