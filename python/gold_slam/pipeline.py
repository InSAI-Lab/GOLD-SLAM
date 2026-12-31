# Copyright (C) 2026 Weicong Zhang.
# Developer: Weicong Zhang <2012303830@qq.com>
# SPDX-License-Identifier: GPL-3.0-or-later

"""Validate the timestamp-preserving frontend-to-mapper stream."""
import csv
import json
from pathlib import Path


def verify_stream(work, window, keyframe_stride):
    work = Path(work)
    def rows(name):
        with (work/name).open() as stream:
            return list(csv.DictReader(stream))
    sent = rows('frontend/stream.csv')
    mapped = rows('mapping/raw/completed.csv')
    depth = rows('mapping/depth/frames.csv')
    poses = sum(bool(x.strip()) for x in (work/'frontend/trajectory_post_vio.txt').read_text().splitlines())
    if not sent or len(sent) != len(mapped) or len(sent) != poses:
        raise RuntimeError('Streaming frame counts differ; keep working files for inspection')
    for i, (source, target) in enumerate(zip(sent, mapped)):
        if int(source['index']) != i or int(target['index']) != i or source['stamp_ns'] != target['stamp_ns']:
            raise RuntimeError('Streaming observation order/timestamps differ')
        if int(target['keyframe']) != int((i+1) % keyframe_stride == 0):
            raise RuntimeError('Streaming keyframe schedule differs')
    expected_depth = [(i, row['stamp_ns']) for i, row in enumerate(sent) if (i+1) % keyframe_stride == 0]
    if [(int(row['index']), row['stamp_ns']) for row in depth] != expected_depth:
        raise RuntimeError('Streaming DAP schedule/timestamps differ')
    peak = max(int(row['in_flight']) for row in sent)
    if peak > window or any(int(row['in_flight']) <= 0 for row in sent):
        raise RuntimeError('Streaming window exceeded')
    result = {'frames': len(sent), 'keyframes': len(depth), 'ordered_timestamps_verified': True,
              'window': window, 'peak_in_flight': peak,
              'backpressure_wait_s': sum(float(row['wait_s']) for row in sent)}
    (work/'pipeline.json').write_text(json.dumps(result, indent=2)+'\n')
    return result
