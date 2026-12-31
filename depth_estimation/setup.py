# SPDX-License-Identifier: GPL-3.0-or-later

"""Install and verify the pinned upstream DAP source and inference dependencies."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
import yaml

ROOT = Path(__file__).resolve().parent
MODEL = yaml.safe_load((ROOT.parent/'config/models.yaml').read_text())['dap']
GIT_ENV = {k: v for k, v in os.environ.items() if k not in ('LD_LIBRARY_PATH', 'LD_PRELOAD')}
NAMES = ['networks', 'depth_anything_v2_metric', 'config', 'depth_anything_utils.py', 'LICENSE', 'README.md']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def installed_source():
    marker = ROOT/'DAP/.source_manifest.json'
    if not marker.is_file():
        return False
    data = json.loads(marker.read_text())
    if data['revision'] != MODEL['source']['revision']:
        return False
    for name, expected in data['files'].items():
        path = ROOT/'DAP'/name
        if not path.is_file() or digest(path) != expected:
            raise RuntimeError('Installed DAP source was modified; preserve your changes before reinstalling: '+str(path))
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--python', default='/opt/venv/bin/python')
    args = parser.parse_args()
    if not installed_source() or args.source is not None:
        with tempfile.TemporaryDirectory() as temporary:
            source = args.source
            if source is None:
                source = Path(temporary)/'DAP'
                for attempt in range(3):
                    try:
                        subprocess.run(['git', 'clone', MODEL['source']['repository']+'.git', str(source)], env=GIT_ENV, check=True)
                        subprocess.run(['git', '-C', str(source), 'checkout', '--detach', MODEL['source']['revision']], env=GIT_ENV, check=True)
                        break
                    except subprocess.CalledProcessError:
                        if attempt == 2:
                            raise
                        shutil.rmtree(source, ignore_errors=True)
                        time.sleep(2)
            revision = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], env=GIT_ENV, text=True).strip()
            if revision != MODEL['source']['revision']:
                raise ValueError('Wrong DAP source revision: '+revision)
            if subprocess.check_output(['git', '-C', str(source), 'status', '--porcelain', '--untracked-files=no'], env=GIT_ENV, text=True).strip():
                raise ValueError('DAP source checkout has tracked modifications')
            files = {}
            copies = []
            for name in NAMES:
                src = source/name
                candidates = src.rglob('*') if src.is_dir() else [src]
                for item in candidates:
                    if not item.is_file() or '__pycache__' in item.parts or item.suffix in ('.pth', '.pt', '.pyc'):
                        continue
                    rel = item.relative_to(source)
                    dst = ROOT/'DAP'/rel
                    if dst.exists() and digest(dst) != digest(item):
                        raise RuntimeError('Existing DAP file differs from the pinned source; preserve it before reinstalling: '+str(dst))
                    copies.append((item, dst))
                    files[str(rel)] = digest(item)
            for item, dst in copies:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, dst)
            (ROOT/'DAP/.source_manifest.json').write_text(json.dumps(dict(revision=revision, files=files), indent=2)+'\n')
    python_version = subprocess.check_output([args.python, '-c', 'import sys; print(sys.version)'], text=True).strip()
    expected = dict(requirements_sha256=digest(ROOT/'requirements.txt'), python=python_version)
    stamp = ROOT/'vendor/.install.json'
    if not stamp.is_file() or json.loads(stamp.read_text()) != expected:
        subprocess.run([args.python, '-m', 'pip', 'install', '--retries', '3', '--target', str(ROOT/'vendor'), '--upgrade', '--no-deps', '-r', str(ROOT/'requirements.txt')], check=True)
        stamp.write_text(json.dumps(expected, indent=2)+'\n')
    print('Pinned DAP source and inference dependencies installed. Model assets: tools/gold prepare-models.')


if __name__ == '__main__':
    main()
