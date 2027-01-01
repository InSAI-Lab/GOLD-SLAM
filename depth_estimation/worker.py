# SPDX-License-Identifier: GPL-3.0-or-later
"""Persistent DAP inference called directly by the mapping process."""
from pathlib import Path
import sys
import os
import hashlib
import ctypes

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent/'vendor'))
os.environ.setdefault('DAP_ROOT', str(Path(__file__).resolve().parent/'DAP'))
from backend import DapDepthBackend

model = mask = hashes = buffers = None
index = 0
precision = 'fp16'


class BufferedDepth:
    """One inference thread, one reusable set of pinned transfer buffers."""
    def __init__(self):
        self.packed = os.environ.get('GOLD_DAP_PACKED') == '1'
        self.shape = None
        self.stream = torch.cuda.current_stream()
        # Match the CPU's float32 division, including rounding for every code.
        self.lut = torch.arange(256, dtype=torch.float32).div_(255).cuda()

        if self.packed:
            path = Path(__file__).resolve().parents[1]/'build/mapping/libgold_normalize.so'
            self.normalize = ctypes.CDLL(str(path)).goldNormalizeBGR
            ptr = ctypes.c_void_p
            self.normalize.argtypes = [ptr, ptr, ptr, ctypes.c_int, ptr]
            self.normalize.restype = ctypes.c_int
            self.lut = ((self.lut.view(1,1,1,256)-model.mean)/model.std).contiguous()

    def _device_inference(self):
        h, w = self.shape
        if self.packed:
            code = self.normalize(self.device.data_ptr(),self.lut.data_ptr(),
                                  self.image.data_ptr(), h*w, self.stream.cuda_stream)
            if code:
                raise RuntimeError(f'DAP normalization failed (CUDA {code})')
            image = self.image
        else:
            image = self.lut.index_select(0, self.device.flatten().int()).view(1, 3, h, w)
        return model.predict(image,normalized=self.packed).float()

    def run(self, bgr):
        h, w = bgr.shape[:2]
        with torch.cuda.stream(self.stream):
            if self.shape != (h, w):
                layout = (h,w,3) if self.packed else (3,h,w)
                self.host = torch.empty(layout, dtype=torch.uint8, pin_memory=True)
                if self.packed:
                    self.image = torch.empty((1,3,h,w),dtype=torch.float32,device='cuda')
                self.device = torch.empty_like(self.host, device='cuda')
                self.result = torch.empty((h, w), dtype=torch.float32, pin_memory=True)
                self.shape = (h, w)
            # A packed upload only strips ROS row padding. The device
            # kernel then handles color order, layout and normalization.
            np.copyto(self.host.numpy(), bgr if self.packed else bgr.transpose(2, 0, 1)[::-1])
            self.device.copy_(self.host, non_blocking=True)
            self.result.copy_(self._device_inference(), non_blocking=True)
        # The CPU LiDAR fusion consumes depth immediately. Wait for this copy.
        self.stream.synchronize()
        return self.result.numpy()


def initialize(weights, mask_path):
    global model, mask, buffers, hashes, precision, index
    precision = os.environ.get('GOLD_DAP_PRECISION', 'fp16')
    if precision not in ('fp16', 'fp32'):
        raise ValueError('GOLD_DAP_PRECISION must be fp16 or fp32')
    buffered = os.environ.get('GOLD_DAP_BUFFERED') == '1'
    cwd = os.getcwd()
    with torch.random.fork_rng(devices=[0]):
        try:
            model = DapDepthBackend(weights=weights, depth_only=buffered,
                                    fp16_weights=buffered and precision=='fp16' and
                                    os.environ.get('GOLD_DAP_FP16_WEIGHTS')=='1',
                                    config=str(Path(os.environ['DAP_ROOT'])/'config/infer.yaml'))
        finally:
            os.chdir(cwd)
    mask = cv2.imread(mask_path, 0)>127 if mask_path else None
    buffers = BufferedDepth() if buffered else None
    index = 0
    if hashes is not None:
        hashes.close()
    hashes = open(Path(os.environ['ODGS_DEPTH_OUTPUT'])/'prediction_hashes.csv', 'w', buffering=1)
    hashes.write("index,sha256\n")
    return True


@torch.inference_mode()
def _infer(bgr):
    with torch.autocast('cuda', dtype=torch.float16, enabled=precision=='fp16'):
        if buffers is not None:
            return buffers.run(bgr)
        return model.predict(model.tensor(bgr[:, :, ::-1].copy())).float().cpu().numpy()


def predict(image, height, width, step):
    global index
    bgr = np.frombuffer(image, 'u1').reshape(height, step)[:, :width*3].reshape(height, width, 3)
    depth = _infer(bgr)
    if mask is not None:
        depth[~mask] = 0
    data = depth.astype('f4', copy=False).tobytes()
    hashes.write(f'{index},{hashlib.sha256(data).hexdigest()}\n')
    index += 1
    return data


def warmup(width, height):
    """Initialize inference kernels before starting the real-time sensor clock."""
    with torch.random.fork_rng(devices=[0]):
        _infer(np.zeros((height, width, 3), dtype=np.uint8))
    return True
