#!/usr/bin/env bash
set -e
source /opt/ros/noetic/setup.bash
if [[ -f /workspace/build/ros/devel/setup.bash ]]; then source /workspace/build/ros/devel/setup.bash; fi
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
cd /workspace
exec "$@"
