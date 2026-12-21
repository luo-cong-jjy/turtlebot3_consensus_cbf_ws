#!/usr/bin/env bash
set -euo pipefail
corridor_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$corridor_script_dir/run_eight_candidate_update.sh" --corridor-geometry-candidate "$@"
