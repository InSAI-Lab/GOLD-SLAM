# Copyright (C) 2026 Weicong Zhang.
# Developer: Weicong Zhang <2012303830@qq.com>
# SPDX-License-Identifier: GPL-3.0-or-later

"""Shared loader paths for the native runner and its environment checks."""
import os
from pathlib import Path
from .config import ROOT, environment


def native_environment(config, output):
    env = environment(config, output)
    # Load libraries from this build and the configured dependency environment.
    driver_paths=[p for p in os.environ.get('LD_LIBRARY_PATH','').split(':') if p and any(t in p.lower() for t in ('nvidia','driver','cuda/compat')) and 'stubs' not in p]
    # Use the same CUDA/cuDNN libraries as the Python PyTorch wheel. Mixing
    # system and wheel versions can change embedded inference numerics.
    torch_gpu_paths=sorted(str(p) for p in Path('/opt/venv/lib').glob('python*/site-packages/nvidia/*/lib'))
    env['LD_LIBRARY_PATH']=':'.join([str(ROOT/'build/ros/devel/lib')]+driver_paths+torch_gpu_paths+['/usr/lib/x86_64-linux-gnu','/opt/ros/noetic/lib','/usr/local/lib','/usr/local/cuda/lib64','/usr/local/nvidia/lib64','/usr/local/nvidia/lib','/opt/venv/lib'])
    env['ROS_PACKAGE_PATH']=str(ROOT/'build/ros/src')+':/opt/ros/noetic/share'
    return env
