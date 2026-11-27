"""Trainable full-Qwen native token grids with synchronized frozen road motion."""

import importlib.util
import json
import weakref
from pathlib import Path

import numpy as np
import torch
from torch import nn

from common import digest, read_path
from motion_head import MotionPair


def dependency(path, name):
    spec = importlib.util.spec_from_file_location(name, str(read_path(path)))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Normalization(nn.Module):
    def __init__(self, path):
        super().__init__()
        with np.load(read_path(path), allow_pickle=False) as values:
            for key in values.files:
                self.register_buffer(key, torch.from_numpy(values[key].copy()).float())

    def forward(self, *values):
        return [(value.float() - getattr(self, key + '_center')) / getattr(self, key + '_scale')
                for key, value in zip(('motion4', 'motion5', 'road', 'cabin'), values)]


class NativeMotionRaw(nn.Module):
    def __init__(self, spec, root, mode='motion_cross', device=None):
        super().__init__()
        self.device = torch.device('cuda' if device is None else device)
        self.spec, self.root = spec, Path(root)
        upstream = dependency(Path(spec['upstream_adapter_source']) / 'adapter_model.py', 'upstream_native_adapter')
        self.native = upstream.NativeAdapters(spec['upstream_spec'], mode='direct_fusion', device=self.device)
        # Keep the proven tokenizer/backbone/LoRA path, not its old terminal-only classifier.
        self.native.head = nn.Identity()
        self.pool = dependency(Path(spec['upstream_spec']['native_cache_source']) / 'native_video.py', 'native_pool')
        lock = json.loads((self.root / 'WARM_SELECTION_LOCK.json').read_text())
        if digest(read_path(lock['checkpoint'])) != lock['checkpoint_sha256']:
            raise RuntimeError('Common warm checkpoint changed')
        stats = self.root / 'warm/normalization.npz'
        if digest(stats) != lock['normalization_sha256']:
            raise RuntimeError('Train-only normalization changed')
        self.warm_state = torch.load(read_path(lock['checkpoint']), map_location='cpu', weights_only=False)['model']
        self.norm = Normalization(stats).to(self.device)
        self.replace_head(mode)
        legacy_path = Path(spec['project']) / 'experiments/daadx_available_20261029_v1/models.py'
        for path in (str(legacy_path), spec['i3d_checkpoint'], spec['i3d_config']['weights'], spec['i3d_config']['i3d_source']):
            if digest(read_path(path)) != spec['input_sha256'][path]:
                raise RuntimeError('Frozen motion implementation or weights changed')
        legacy = dependency(legacy_path, 'frozen_i3d_control')
        i3d = dependency(spec['i3d_config']['i3d_source'], 'fixed_i3d_backbone')
        initial = torch.load(read_path(spec['i3d_config']['weights']), map_location='cpu', weights_only=True)
        self.motion = legacy.OfficialI3DControl(i3d.InceptionI3d, 'road_only', initial, dropout=0.45)
        selected = torch.load(read_path(spec['i3d_checkpoint']), map_location='cpu', weights_only=False)
        self.motion.load_state_dict(selected['model'], strict=True)
        self.motion.requires_grad_(False).eval().to(self.device)
        self.grid_grad_norm = {}
        self.grid_receipts = {}

    @property
    def backbone(self):
        return self.native.backbone

    @property
    def targets(self):
        return self.native.targets

    def replace_head(self, mode):
        self.mode = mode
        self.head = MotionPair(mode, self.warm_state).to(self.device)

    def train(self, mode=True):
        super().train(mode)
        if hasattr(self, 'motion'):
            self.motion.eval()
        return self

    @torch.no_grad()
    def motion_features(self, road):
        values = {}
        def save(key):
            def callback(_module, _args, output):
                values[key] = output.mean((3, 4)).transpose(1, 2).float()
            return callback
        handles = [self.motion.encoders[0]._modules[name].register_forward_hook(save(key))
                   for name, key in [('Mixed_4f', 'motion4'), ('Mixed_5c', 'motion5')]]
        try:
            rgb = road.to(self.device).unsqueeze(0).flip(1).div(127.5).sub(1)
            self.motion.eval()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                self.motion(rgb, rgb)
        finally:
            for handle in handles:
                handle.remove()
        return values['motion4'], values['motion5']

    def encode_regions(self, video, metadata, view):
        captured = []
        def hook(_module, _args, kwargs, output):
            grid = self.pool.pool_video_tokens(output.last_hidden_state, kwargs['input_ids'],
                   self.backbone.config.video_token_id, kwargs['video_grid_thw'],
                   self.backbone.config.vision_config.spatial_merge_size)
            captured.append(grid.reshape(1, 40, 5120))
        handle = self.backbone.get_base_model().model.register_forward_hook(hook, with_kwargs=True)
        try:
            terminal = self.native.encode([video], [metadata], [view])
        finally:
            handle.remove()
        if len(captured) != 1:
            raise RuntimeError('Expected one actual native-video model forward')
        grid = captured[0]
        self.grid_receipts[view] = {'shape': list(grid.shape), 'requires_grad': grid.requires_grad}
        if torch.is_grad_enabled():
            if not grid.requires_grad:
                raise RuntimeError('Native token grids were detached from the trainable Qwen graph')
            reference = weakref.ref(self)
            def record(grad):
                model = reference()
                if model is not None:
                    model.grid_grad_norm[view] = float(grad.detach().float().norm().cpu())
            grid.register_hook(record)
        return torch.cat((grid, terminal[:, None]), 1)

    def forward(self, road, cabin, road_meta, cabin_meta, return_tokens=False):
        m4, m5 = self.motion_features(road)
        r = self.encode_regions(road, road_meta, 'road')
        c = self.encode_regions(cabin, cabin_meta, 'cabin')
        with torch.autocast('cuda', enabled=False):
            output = self.head(*self.norm(m4, m5, r, c))
        if return_tokens:
            output.update(road_tokens=r, cabin_tokens=c, motion4=m4, motion5=m5)
        return output
