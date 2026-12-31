# SPDX-License-Identifier: GPL-3.0-or-later

"""GOLD-SLAM's DAP adapter; upstream network code retains its own license."""
import os
import sys
from pathlib import Path

import torch
import yaml


class DapDepthBackend:
    def __init__(self, weights, config):
        root = Path(os.environ['DAP_ROOT'])
        sys.path.insert(0, str(root))
        from networks.models import make
        # Upstream construction resolves relative model paths from its root.
        os.chdir(root)
        self.weights = Path(weights)
        self.mean = torch.tensor([.485, .456, .406], device='cuda').view(1, 3, 1, 1)
        self.std = torch.tensor([.229, .224, .225], device='cuda').view(1, 3, 1, 1)
        self.model = make(yaml.safe_load(Path(config).read_text())['model'])
        state = torch.load(self.weights, map_location='cpu', weights_only=True)
        state = {k.removeprefix('module.'): v for k, v in state.items()}
        incompatible = self.model.load_state_dict(state, strict=False)
        self.load_audit = dict(missing=incompatible.missing_keys, unexpected=incompatible.unexpected_keys)
        # Official weights include training-epoch metadata, not a network tensor.
        if incompatible.missing_keys or set(incompatible.unexpected_keys) - {'epoch'}:
            raise RuntimeError('DAP checkpoint is incompatible: '+str(self.load_audit))
        self.model.cuda().eval()

    def tensor(self, rgb):
        return torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float().div_(255).unsqueeze(0).cuda()

    @torch.inference_mode()
    def predict(self, tensor):
        return self.model((tensor-self.mean)/self.std)['pred_depth'][0, 0] * 100.
