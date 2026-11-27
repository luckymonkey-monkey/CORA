"""Full native-video Qwen with vision+decoder adapters and explicit reference views."""

import importlib.util
import json
import re
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from common import digest, encoder_class, read_path


def dependency(path, name):
    spec = importlib.util.spec_from_file_location(name, str(read_path(path)))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SemanticHead(nn.Module):
    def __init__(self, head_class, checkpoint, mode, device):
        super().__init__()
        if mode not in ('direct_fusion', 'semantic_cora', 'joint_fusion', 'joint_cora'):
            raise ValueError('Unknown native end-to-end comparison')
        self.mode = mode
        self.base = head_class('terminal_fusion')
        self.base.load_state_dict(checkpoint['model'])
        if mode in ('semantic_cora', 'joint_cora'):
            self.relation = nn.Sequential(nn.LayerNorm(47), nn.Linear(47, 128), nn.GELU(), nn.Dropout(0.3))
            self.gate = nn.Sequential(nn.Linear(128, 128), nn.Sigmoid())
            self.correction = nn.Linear(128, 7)
            nn.init.zeros_(self.correction.weight)
            nn.init.zeros_(self.correction.bias)
        if mode in ('joint_fusion', 'joint_cora'):
            self.joint = nn.Sequential(nn.LayerNorm(5120), nn.Linear(5120, 128), nn.GELU(), nn.Dropout(0.3))
            self.joint_correction = nn.Linear(128, 7)
            nn.init.zeros_(self.joint_correction.weight)
            nn.init.zeros_(self.joint_correction.bias)
        self.to(device)

    def forward(self, road, cabin, joint=None):
        r, c = self.base.road.readout(road), self.base.cabin.readout(cabin)
        expected, observed = self.base.expected(r), self.base.observed(c)
        logits = self.base.classifier(torch.cat((r, c), dim=-1))
        if self.mode in ('semantic_cora', 'joint_cora'):
            p = expected.softmax(-1).clamp_min(1e-6).detach()
            q = observed.softmax(-1).clamp_min(1e-6).detach()
            log_ratio = q.log() - p.log()
            relation = torch.cat((q - p, (q - p).abs(), log_ratio,
                                  (q * log_ratio).sum(-1, keepdim=True), (p * q).sum(-1, keepdim=True)), -1)
            logits = logits + self.correction(self.gate(r) * self.relation(relation))
        if self.mode in ('joint_fusion', 'joint_cora'):
            if joint is None:
                raise ValueError('The joint head requires an actual joint Qwen conversation')
            logits = logits + self.joint_correction(self.joint(joint))
        return {'logits': logits, 'expected': expected, 'observed': observed}


class NativeAdapters(nn.Module):
    def __init__(self, spec, mode='joint_cora', device=None):
        super().__init__()
        from peft import LoraConfig, get_peft_model
        self.device = torch.device('cuda' if device is None else device)
        project, weights = Path(spec['project']), Path(spec['weights'])
        for path, expected in spec['dependency_sha256'].items():
            if digest(read_path(path)) != expected:
                raise RuntimeError('An immutable native dependency changed')
        if digest(read_path(weights) / 'MODEL_COPY_COMPLETE.json') != spec['base_weight_receipt_sha256']:
            raise RuntimeError('Original Qwen weight receipt changed')
        encoder = encoder_class(project)(read_path(weights), self.device)
        self.processor = encoder.processor
        self.mode = mode
        raw = encoder.backbone
        depth = raw.config.vision_config.depth
        vision, decoder = [], []
        for name, module in raw.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            vm = re.search(r'\.visual\.blocks\.(\d+)\.attn\.(qkv|proj)$', name)
            lm = re.search(r'language_model\.layers\.(\d+)\.', name)
            if vm and int(vm.group(1)) >= depth - 4:
                vision.append(name)
            if lm and int(lm.group(1)) >= 56 and name.endswith(('.q_proj', '.v_proj')):
                decoder.append(name)
        if len(vision) != 8 or len(decoder) != 4:
            raise RuntimeError('Unexpected actual vision or decoder adapter modules')
        self.targets = {'vision': vision, 'decoder': decoder}
        self.backbone = get_peft_model(raw, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                                       target_modules=vision + decoder, bias='none'))
        self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        if any(p.requires_grad for name, p in self.backbone.named_parameters() if 'lora_' not in name):
            raise RuntimeError('Only adapters may update the original base model')
        head_module = dependency(Path(spec['native_head_source']) / 'native_heads.py', 'sealed_native_heads')
        if digest(read_path(spec['warm_checkpoint'])) != spec['warm_checkpoint_sha256']:
            raise RuntimeError('Warm-start checkpoint changed')
        warm = torch.load(read_path(spec['warm_checkpoint']), map_location='cpu', weights_only=False)
        self.head = SemanticHead(head_module.NativeFusion, warm, mode, self.device)
        native = dependency(Path(spec['native_cache_source']) / 'native_video.py', 'sealed_native_video')
        self.questions = native.QUESTIONS
        self.input_receipts = []

    def encode(self, videos, metadata, views):
        content = []
        if len(videos) == 1:
            content = [{'type': 'video'}, {'type': 'text', 'text': self.questions[views[0]]}]
        else:
            for view in views:
                content.extend([{'type': 'text', 'text': 'Road camera video:' if view == 'road' else 'Cabin camera video:'},
                                {'type': 'video'}])
            content.append({'type': 'text', 'text': 'Use the road and cabin together to represent the maneuver '
                            'and contextual driver response. Consider straight driving, stopping, left turn, '
                            'left lane change, right turn, right lane change, and U-turn.'})
        rgb = []
        for value, meta in zip(videos, metadata):
            if value.shape != (3, 16, 224, 224) or len(meta.frames_indices) != 16:
                raise ValueError('Expected 16 source frames at 224x224 resolution')
            rgb.append(value.flip(0).permute(1, 0, 2, 3).to(torch.uint8).contiguous())
        text = self.processor.apply_chat_template([{'role': 'user', 'content': content}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = self.processor(text=[text], videos=rgb, video_metadata=metadata,
                    do_sample_frames=False, do_resize=False, return_tensors='pt').to(self.device)
        if (inputs['video_grid_thw'].tolist() != [[8, 14, 14]] * len(videos)
                or inputs['input_ids'].shape[1] > 4096 or 'pixel_values' in inputs):
            raise ValueError('Native video input budget or modality changed')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            hidden = self.backbone.get_base_model().model(**inputs, use_cache=False, return_dict=True).last_hidden_state
        last = int(inputs['attention_mask'][0].sum()) - 1
        if not any(row['views'] == views for row in self.input_receipts):
            self.input_receipts.append({'views': views, 'tokens': inputs['input_ids'].shape[1]})
        return hidden[:, last].float()

    def forward(self, road, cabin, road_meta, cabin_meta, return_readouts=False):
        r = self.encode([road], [road_meta], ['road'])
        c = self.encode([cabin], [cabin_meta], ['cabin'])
        joint = None
        if self.mode in ('joint_fusion', 'joint_cora'):
            joint = self.encode([road, cabin], [road_meta, cabin_meta], ['road', 'cabin'])
        with torch.autocast('cuda', enabled=False):
            output = self.head(r, c, joint)
        if return_readouts:
            output.update(road_readout=r, cabin_readout=c)
        return output


def objective(output, target, gaze, weight):
    # Retain class weighting under microbatch1; weighted mean would cancel it.
    return (F.cross_entropy(output['logits'], target, weight=weight, label_smoothing=0.05,
                            reduction='none').mean()
            + 0.2 * F.cross_entropy(output['expected'], gaze)
            + 0.2 * F.cross_entropy(output['observed'], gaze))
