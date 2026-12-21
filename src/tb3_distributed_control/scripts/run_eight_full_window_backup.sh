#!/usr/bin/env bash
set -euo pipefail
full_window_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$full_window_script_dir/run_eight_corridor_geometry.sh" --full-window-backup-candidate "$@"
