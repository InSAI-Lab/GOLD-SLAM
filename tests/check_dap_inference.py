#!/usr/bin/env python3
# Copyright (C) 2026 Weicong Zhang.
# SPDX-License-Identifier: GPL-3.0-or-later
"""GPU check for the embedded depth worker, including padded ROS image rows."""
import argparse
import gc
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import time

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'depth_estimation'))
import worker


def check(weights, precision, samples, directory):
    height, width = 512, 1024
    stride = width*3+8
    rng = np.random.default_rng(1)
    images = [rng.integers(0, 256, size=(height,stride), dtype=np.uint8).tobytes()
              for _ in range(4)]
    os.environ.update(ODGS_DEPTH_OUTPUT=directory, GOLD_DAP_PRECISION=precision)
    mask = np.full((height,width),255,dtype=np.uint8)
    mask[-7:,:]=0
    path = str(Path(directory)/'mask.png')
    if not cv2.imwrite(path,mask):
        raise RuntimeError('Cannot write input mask')
    outputs = []
    for mode, packed, half in [('0','0','0'),('1','0','0'),('1','1','0'),('1','1','1')]:
        os.environ.update(GOLD_DAP_BUFFERED=mode,GOLD_DAP_PACKED=packed,GOLD_DAP_FP16_WEIGHTS=half)
        worker.model=worker.buffers=None
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        worker.initialize(str(weights),path)
        worker.warmup(width,height)
        elapsed, digests = [], []
        for i in range(samples+4):
            t = time.perf_counter()
            data = worker.predict(images[i%4],height,width,stride)
            elapsed.append((time.perf_counter()-t)*1000)
            depth = np.frombuffer(data,'f4').reshape(height,width)
            if not np.isfinite(depth).all() or depth[-7:].any() or not (depth>0).any():
                raise AssertionError('Invalid depth or masking')
            digests.append(hashlib.sha256(data).digest())
        outputs.append(digests)
        print(precision,'buffered',mode,'packed',packed,'half_weights',half,'median_ms',np.median(elapsed[4:]),
              'allocated_peak_MiB',torch.cuda.max_memory_allocated()/2**20,flush=True)
    if any(output!=outputs[0] for output in outputs[1:]):
        raise AssertionError('Depth changed for '+precision)
    print(precision,len(outputs[0]),'depth tensors byte-identical',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights',type=Path,default=ROOT/'depth_estimation/weights/model.pth')
    parser.add_argument('--samples',type=int,default=20)
    args = parser.parse_args()
    if args.samples<1:
        parser.error('--samples must be positive')
    with tempfile.TemporaryDirectory() as tmp:
        for precision in ('fp16','fp32'):
            check(args.weights.resolve(),precision,args.samples,tmp)
