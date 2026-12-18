#!/usr/bin/env bash
set -euo pipefail
teacher_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$teacher_script_dir/run_eight_experiment.sh" \
  --method teacher_static --duration 180 --seed 733 --gui --rviz "$@"
