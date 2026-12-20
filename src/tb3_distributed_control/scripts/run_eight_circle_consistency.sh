#!/usr/bin/env bash
set -euo pipefail
circle_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$circle_script_dir/run_eight_experiment.sh" \
  --method ours --duration 180 --seed 733 --successor-backup-guard \
  --full-standard --circle-consistency-candidate --one-shot-scene --gui --rviz "$@"
