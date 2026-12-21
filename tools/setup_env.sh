#!/usr/bin/env bash
set -euo pipefail
exec "${STARVLA_PYTHON:-python3.10}" "${BASH_SOURCE[0]%.sh}.py" "$@"
