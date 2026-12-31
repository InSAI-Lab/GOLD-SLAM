# Copyright (C) 2026 Weicong Zhang.
# Developer: Weicong Zhang <2012303830@qq.com>
# SPDX-License-Identifier: GPL-3.0-or-later

"""Prepare the pinned DAP and LPIPS assets used by the default pipeline."""
import fcntl
import os
from pathlib import Path
import subprocess
import yaml
from .config import ROOT
from .downloads import download


def prepare(args):
    manifest = yaml.safe_load((ROOT / 'config/models.yaml').read_text())
    assets = ROOT / 'assets/weights'
    assets.mkdir(parents=True, exist_ok=True)
    with (assets / '.prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for asset in [manifest['dap']['weights'], *manifest['lpips']['inputs'].values()]:
            download(asset, ROOT / asset['destination'])
        subprocess.run([args.python, str(ROOT / 'depth_estimation/setup.py'), '--python', args.python], check=True)
        env = dict(os.environ, TORCH_HOME=str(assets / 'cache'))
        subprocess.run([args.python, str(ROOT / 'tools/setup_models.py')], env=env, check=True)
    print('Models prepared and input checksums verified. Run tools/gold doctor --config YOUR_RUN.yaml.')
