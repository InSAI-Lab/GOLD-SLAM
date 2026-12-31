#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later

set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
component="${1:-all}"
set +u
source /opt/ros/noetic/setup.bash
set -u
if [[ "$component" == all || "$component" == frontend ]]; then
  ( # Keep ROS/PCL library overrides local; preserve the GPU driver search path for mapping.
  mkdir -p "$ROOT_DIR/build/ros/src"
  for name in frontend input interfaces; do ln -sfn "../../../src/$name" "$ROOT_DIR/build/ros/src/$name"; done
  for name in rpg_vikit livox_messages; do ln -sfn "../../../third_party/$name" "$ROOT_DIR/build/ros/src/$name"; done
  cd "$ROOT_DIR/build/ros"
  export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:/opt/ros/noetic/lib:/usr/local/lib
  catkin_make -DPYTHON_EXECUTABLE=/usr/bin/python3 -DCMAKE_MODULE_PATH="$ROOT_DIR/cmake" -DCMAKE_PROJECT_INCLUDE="$ROOT_DIR/cmake/pcl_abi.cmake" -j"${GOLD_BUILD_JOBS:-2}"
  )
fi
if [[ "$component" == all || "$component" == mapping ]]; then
  set +u
  source "$ROOT_DIR/build/ros/devel/setup.bash"
  set -u
  arch="${GOLD_CUDA_ARCHITECTURES:-}"
  if [[ -z "$arch" ]]; then
    arch="$(/opt/venv/bin/python -c 'import torch; a,b=torch.cuda.get_device_capability(); print(str(a)+str(b))')"
  fi
  [[ "$arch" =~ ^[0-9]+(\;[0-9]+)*$ ]] || { echo 'Use numeric CUDA architectures, e.g. 89 or 86;89;120' >&2; exit 2; }
  torch_prefix="$(/opt/venv/bin/python -c 'import torch; print(torch.utils.cmake_prefix_path)')"
  cmake -S "$ROOT_DIR/src/mapping" -B "$ROOT_DIR/build/mapping" \
    -DCMAKE_BUILD_TYPE=Release -U FFI_LIB -DCMAKE_CUDA_ARCHITECTURES="$arch" \
    -DCMAKE_PREFIX_PATH="$ROOT_DIR/build/ros/devel;$torch_prefix;/opt/ros/noetic" \
    -DPython3_ROOT_DIR=/opt/venv -DPython3_EXECUTABLE=/opt/venv/bin/python \
    -DGOLD_WITH_TENSORRT="${GOLD_WITH_TENSORRT:-OFF}"
  cmake --build "$ROOT_DIR/build/mapping" -j"${GOLD_BUILD_JOBS:-2}"
fi
