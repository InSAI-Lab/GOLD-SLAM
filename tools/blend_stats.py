# Copyright (C) 2026 Weicong Zhang.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Measure real compositing events, not bounding-box overlaps or list lengths."""
import csv
from pathlib import Path
import struct

import numpy as np


def density_summary(model, folder, test_ids):
    with (Path(folder)/'blends.csv').open() as stream:
        rows=[r for r in csv.DictReader(stream) if r['split']=='test']
    if [int(r['frame_index']) for r in rows]!=test_ids:
        raise ValueError('Unpaired compositing statistics')
    samples=sum(int(r['valid_pixels']) for r in rows)
    events=sum(int(r['blends']) for r in rows)
    with Path(model).open('rb') as f:
        count,=struct.unpack('<q',f.read(8))
    if count<=0 or samples<=0 or events<=0:
        raise ValueError('Empty map or compositing statistics')
    # Last eight float32 attributes in the planar BIN are logit, scale and wxyz.
    offset=Path(model).stat().st_size-8*count*4
    if offset not in [8+count*4*(3+3*(degree+1)**2) for degree in range(4)]:
        raise ValueError('Unrecognized Gaussian layout')
    logits=np.memmap(model,dtype='<f4',mode='r',offset=offset,shape=(count,))
    return dict(blends_per_pixel=events/samples,opacity_low=float((logits < -np.float32(np.log(9.))).mean()),
                below_floor=float((logits < -np.float32(np.log(254.))).mean()),
                opacity_high=float((logits > np.float32(np.log(9.))).mean()))


def measure_saved(report_dir, observation_run):
    """Add counts for a saved online map, without training or replacing its RGB."""
    import hashlib
    import json
    import shutil
    import subprocess
    import tempfile
    import yaml
    from benchmark600 import ROOT, digest, rows, load, native_environment, require

    report=load(report_dir/'comparison.json')
    meta=load(report_dir/'summary.json')
    model=report_dir/'plus/model/gaussians.bin'
    require(digest(model)==meta['map']['sha256'],'Map hash mismatch')
    work=observation_run/'intermediates'
    inputs=work/'mapping/evaluation_inputs'
    key=hashlib.sha256((inputs/'frames.csv').read_bytes())
    for row in rows(inputs/'frames.csv'):
        key.update(bytes.fromhex(digest(inputs/row['file'])))
    require(key.hexdigest()==report['observations_sha256'],'Different evaluation cameras')
    cfg=yaml.safe_load((observation_run/'config.yaml').read_text())
    # Resolve any missing native options from the current schema, for old captures.
    from gold_slam.config import merge
    cfg=merge(yaml.safe_load((ROOT/'config/defaults.yaml').read_text()),cfg)
    env=native_environment(cfg,work)
    env.update(GOLD_EVAL_BLEND_COUNTS='1',GOLD_EVAL_PSNR='1')
    with tempfile.TemporaryDirectory() as dest:
        result=Path(dest)
        subprocess.run([ROOT/'build/mapping/gold_evaluate',model,inputs,result],
                       env=env,stdout=subprocess.DEVNULL,check=True)
        check=[float(r['psnr_db']) for r in rows(result/'per_frame.csv') if r['split']=='test']
        original=[float(r['psnr_db']) for r in rows(report_dir/'plus/per_frame.csv') if r['split']=='test']
        require(len(check)==len(original) and max(abs(a-b) for a,b in zip(check,original))<1e-4,
                'Replay did not match measured image quality')
        stats=density_summary(model,result,report['test_frames'])
        shutil.copyfile(result/'blends.csv',report_dir/'plus/blends.csv')
        (report_dir/'density_metrics.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
        return stats


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report_dir',type=Path)
    parser.add_argument('observation_run',type=Path)
    args=parser.parse_args()
    print(measure_saved(args.report_dir.resolve(),args.observation_run.resolve()))
