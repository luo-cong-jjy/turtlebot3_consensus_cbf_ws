#!/usr/bin/env bash
set -euo pipefail
geometry_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$geometry_script_dir/run_eight_candidate_update.sh" --geometry-reacquisition-candidate "$@"
