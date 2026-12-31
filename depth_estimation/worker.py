# SPDX-License-Identifier: GPL-3.0-or-later

"""Persistent DAP inference called directly by the mapping process."""
from pathlib import Path
import sys,os,hashlib
import cv2,numpy as np,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parent/'vendor'))
os.environ.setdefault('DAP_ROOT',str(Path(__file__).resolve().parent/'DAP'))
from backend import DapDepthBackend
model=None;mask=None;stream=None;hashes=None;index=0;precision='fp16'

def initialize(weights,mask_path):
 global model,mask,stream,hashes,precision
 precision=os.environ.get('GOLD_DAP_PRECISION','fp16')
 if precision not in ('fp16','fp32'):raise ValueError('GOLD_DAP_PRECISION must be fp16 or fp32')
 # Loading a network must not perturb the mapper's random sampling state.
 cwd=os.getcwd()
 with torch.random.fork_rng(devices=[0]):
  try:model=DapDepthBackend(weights=weights,config=str(Path(os.environ['DAP_ROOT'])/'config/infer.yaml'))
  finally:os.chdir(cwd)
 mask=cv2.imread(mask_path,0)>127 if mask_path else None
 stream=None
 hashes=open(Path(os.environ["ODGS_DEPTH_OUTPUT"])/"prediction_hashes.csv","w",buffering=1);hashes.write("index,sha256\n")
 return True

def predict(image,height,width,step):
 global index
 bgr=np.frombuffer(image,'u1').reshape(height,step)[:,:width*3].reshape(height,width,3)
 rgb=bgr[:,:,::-1].copy()
 with torch.inference_mode(),torch.cuda.stream(stream),torch.autocast('cuda',dtype=torch.float16,enabled=precision=='fp16'):
  depth=model.predict(model.tensor(rgb)).float().cpu().numpy()
 if mask is not None:depth[~mask]=0
 data=depth.astype('f4',copy=False).tobytes();hashes.write(f'{index},{hashlib.sha256(data).hexdigest()}\n');index+=1
 return data


def warmup(width,height):
 """Initialize inference kernels before starting the real-time sensor clock."""
 with torch.random.fork_rng(devices=[0]),torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16,enabled=precision=='fp16'):
  model.predict(model.tensor(np.zeros((height,width,3),dtype=np.uint8)))
 torch.cuda.synchronize()
 return True
