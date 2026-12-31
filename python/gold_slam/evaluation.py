# Copyright (C) 2026 Weicong Zhang.
# Developer: Weicong Zhang <2012303830@qq.com>
# SPDX-License-Identifier: GPL-3.0-or-later

"""Summarize optional map metrics without mixing training and non-keyframe views."""
import csv
import json
import math
from pathlib import Path

METRICS={'psnr':'psnr_db','ssim':'ssim','lpips':'lpips','depth_l1':'depth_l1_m'}


def enabled(config):
    return config['mapping']['enabled'] and any(config.get('evaluation',{}).get(k,False) for k in METRICS)


def summarize(work, config):
    directory=Path(work)/'evaluation'
    with (directory/'per_frame.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    with (Path(work)/'mapping/evaluation_inputs/frames.csv').open() as stream:
        expected=list(csv.DictReader(stream))
    if not rows or [(r['frame_index'],r['split']) for r in rows]!=[(r['frame_index'],r['split']) for r in expected]:
        raise ValueError('Evaluation did not cover the selected frames')
    groups={}
    for split in ('all','train','test'):
        selected=[r for r in rows if split=='all' or r['split']==split]
        values={}
        for option,column in METRICS.items():
            if not config['evaluation'][option]:continue
            series=[float(r[column]) for r in selected if r[column]!='']
            if any(not math.isfinite(v) and not (option=='psnr' and v==math.inf) for v in series):raise ValueError('Invalid metric: '+column)
            if option!='depth_l1' and len(series)!=len(selected):raise ValueError('Missing metric: '+column)
            mean=sum(series)/len(series) if series else None
            values[column]={'mean':'inf' if mean==math.inf else mean,'frames':len(series)}
        groups[split]={'frames':len(selected),'metrics':values}
    timing=json.loads((directory/'timing.json').read_text())
    report={'map_stage':'online' if config['evaluation']['online_map'] else 'final',
            'refinement_applied':config['refinement']['enabled'] and not config['evaluation']['online_map'],
            'frame_stride':config['evaluation']['frame_stride'],'selection':'frame_index % frame_stride == 0',
            'aggregation':'Arithmetic mean of per-frame scores; train and test reported separately.',
            'test_split':'Non-keyframe views from the same input sequence, not a separate trajectory.',
            'rgb_reference':'Input RGB; validity mask applied; no latitude weighting.',
            'depth_reference':'Measured LiDAR radial depth; positive finite reference and rendered depth; metres.',
            'protocol':{'psnr':'masked MSE, maximum signal 1; zero MSE gives positive infinity, represented as inf',
                        'ssim':'11x11 Gaussian window; invalid pixels composited with render background; masked mean',
                        'lpips':'AlexNet spatial_valid_v1; invalid pixels composited with render background',
                        'depth_l1':'Mean absolute error on valid LiDAR pixels, then mean across frames'},
            'timing':timing,'groups':groups}
    (directory/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report
