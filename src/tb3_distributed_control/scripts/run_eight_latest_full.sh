#!/usr/bin/env bash
set -euo pipefail
eight_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$eight_script_dir/run_eight_experiment.sh" \
  --method ours --duration 180 --seed 733 --successor-backup-guard \
  --full-standard --gui --rviz "$@"
