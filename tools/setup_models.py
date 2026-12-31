# SPDX-License-Identifier: GPL-3.0-or-later

"""Export LPIPS assets with portable device buffers and validate before replacement."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile

R = Path(__file__).resolve().parents[1]
D = R/'assets/weights'
D.mkdir(parents=True, exist_ok=True)
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--from-directory', type=Path)
a = p.parse_args()
import torch

torch.set_num_threads(2)
names = ['lpips_alex.pt', 'lpips_alex_valid.pt']
with tempfile.TemporaryDirectory(prefix='.lpips-', dir=D) as temporary:
    target = Path(temporary)
    if a.from_directory:
        for name in names:
            shutil.copy2(a.from_directory/name, target/name)
    else:
        sys.path.insert(0, str(R/'src/mapping/src/lpips'))
        from lpipsPyTorch.modules.lpips import LPIPS
        from masked_lpips import SpatialLPIPS
        model = LPIPS(net_type='alex').eval()
        x = torch.zeros(1, 3, 64, 96)
        with torch.inference_mode():
            torch.jit.trace(model, (x, x)).save(str(target/names[0]))
        model = SpatialLPIPS(target/names[0]).eval()
        with torch.inference_mode():
            torch.jit.trace(model, (x, x, torch.ones(1, 1, 64, 96))).save(str(target/names[1]))
    for name in names:
        model = torch.jit.load(str(target/name), map_location='cpu').eval()
        x = torch.zeros(1, 3, 64, 96)
        inputs = (x, x) if name == names[0] else (x, x, torch.ones(1, 1, 64, 96))
        with torch.inference_mode():
            value = model(*inputs)
        if not torch.isfinite(value).all() or value.abs().max() > 1e-5:
            raise RuntimeError('LPIPS export failed identity check: '+name)
    hashes = {name: hashlib.sha256((target/name).read_bytes()).hexdigest() for name in names}
    for name in names:
        os.replace(target/name, D/name)
    (D/'manifest.json').write_text(json.dumps(hashes, indent=2)+'\n')
print(D)
