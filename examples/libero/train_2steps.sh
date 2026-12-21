#!/usr/bin/env bash
# Single GPU, frozen Qwen3.5-0.8B backbone, two updates on LIBERO Goal.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
exec "${STARVLA_PYTHON:-python3}" "$root/run.py" train \
  --data-mix libero_goal --steps 2 \
  --logging-frequency 1 --eval-interval 100 --save-interval 10000 "$@"
