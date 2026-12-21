#!/usr/bin/env bash
# Full LIBERO schedule on one GPU with a frozen backbone.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
exec "${STARVLA_PYTHON:-python3}" "$root/run.py" train \
  --data-mix libero_all --steps 80000 \
  --logging-frequency 100 --eval-interval 100 --save-interval 10000 "$@"
