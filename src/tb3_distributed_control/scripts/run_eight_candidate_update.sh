#!/usr/bin/env bash
set -euo pipefail
candidate_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$candidate_script_dir/run_eight_circle_consistency.sh" --outbound-update-candidate "$@"
