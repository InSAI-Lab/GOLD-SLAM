# SPDX-License-Identifier: GPL-3.0-or-later

"""DAP adapter for GOLD-SLAM v2. The upstream network retains its own license."""
import os
import sys
from pathlib import Path

import torch
import yaml


class DapDepthBackend:
    def __init__(self, weights, config, *, depth_only=False, fp16_weights=False):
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
        # Validate the full checkpoint first. GOLD consumes only pred_depth,
        # so the independent DPT mask decoder need not be uploaded or run.
        self.depth_only = depth_only
        if depth_only:
            del self.model.core.mask_head
        if fp16_weights:
            # Convert only operators already executed in FP16 by autocast.
            # Keep normalization, embeddings and other buffers in FP32.
            for layer in self.model.modules():
                if isinstance(layer, (torch.nn.Linear, torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
                    layer.half()
        self.model.cuda().eval()

    def tensor(self, rgb):
        return torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float().div_(255).unsqueeze(0).cuda()

    @torch.inference_mode()
    def predict(self, tensor, *, normalized=False):
        image = tensor if normalized else (tensor-self.mean)/self.std
        if not self.depth_only:
            return self.model(image)['pred_depth'][0, 0] * 100.
        core = self.model.core
        patch = getattr(core.pretrained, 'patch_size', 16)
        features = core.pretrained.get_intermediate_layers(
            image, core.intermediate_layer_idx[core.encoder], return_class_token=True)
        depth = core.depth_head(features, image.shape[-2]//patch, image.shape[-1]//patch, patch)
        return (depth[0, 0] * core.max_depth).clamp_min_(0) * self.model.max_depth * 100.
