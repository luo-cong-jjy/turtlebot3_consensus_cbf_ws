#!/usr/bin/env bash
set -euo pipefail
eight_workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
source /opt/ros/noetic/setup.bash
source "$eight_workspace/devel/setup.bash"
export TURTLEBOT3_MODEL=burger
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
eight_package="$(rospack find tb3_distributed_control)"
if [[ "$(realpath "$eight_package")" != "$eight_workspace/src/tb3_distributed_control" ]]; then
  echo "ROS package resolves to another workspace: $eight_package" >&2
  exit 2
fi
exec /usr/bin/python3 -u "$eight_workspace/src/tb3_distributed_control/scripts/tests/run_cbf_eight_development.py" "$@"
