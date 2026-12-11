#!/usr/bin/env bash
# Status of a Kaggle run and the last stage, training and eval lines of its log.
# Usage: scripts/kaggle/status.sh [kernel, default qwesdme/qv-run-e] [lines, default 15]
# A running kernel's log only comes in follow mode (-f), which replays it from the start; the timeout ends it.
set -uo pipefail
cd "$(dirname "$0")/../.."
KERNEL=${1:-qwesdme/qv-run-e}; N=${2:-15}
K="data/kaggle/.venv/bin/python3 scripts/kaggle/kaggle4.py"
$K kernels status "$KERNEL" 2>&1 | tail -n 1
timeout 45 $K kernels logs "$KERNEL" -f 2>/dev/null |
  grep -E '^[0-9]{2}:[0-9]{2}:[0-9]{2} |^step [0-9]+ loss|^eval step|STOP|GATE|Traceback|panicked' | tail -n "$N"
