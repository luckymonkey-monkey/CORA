"""Full Qwen3.6-27B causal multimodal representations, not vision-only features."""

import json
from pathlib import Path

import torch


PROMPTS = {
    'road': 'Analyze these road-camera frames in temporal order. Represent the visible road context.',
    'cabin': 'Analyze these driver-camera frames in temporal order. Represent the visible driver response.',
    'gaze': 'Analyze these gaze-camera frames in temporal order. Represent the visible gaze response.',
}


def pool_frame_tokens(hidden, input_ids, image_token_id, grid, merge_size):
    if hidden.shape[0] != 1 or input_ids.shape[0] != 1:
        raise ValueError('A stream is encoded as one independent conversation')
    counts = (grid.prod(dim=-1) // (merge_size**2)).tolist()
    features = hidden[0][input_ids[0] == image_token_id]
    if any(count <= 0 for count in counts) or sum(counts) != features.shape[0]:
        raise RuntimeError('Image placeholders disagree with the processor token grid')
    return torch.stack([value.float().mean(0) for value in features.split(counts)])


class QwenFullTemporalEncoder:
    def __init__(self, weights: Path, device, max_tokens=4096):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        original = json.loads((weights / 'model.safetensors.index.json').read_text())
        if not any('language_model.' in key for key in original['weight_map']):
            raise RuntimeError('A vision-only export cannot substitute for the full 27B model')
        required = original['metadata']['total_size']
        free, _ = torch.cuda.mem_get_info(device)
        if free < required + 8 * 1024**3:
            raise RuntimeError('Insufficient GPU reserve for full BF16 weights; no automatic quantization/fallback')
        self.device = device
        self.max_tokens = max_tokens
        self.backbone = AutoModelForImageTextToText.from_pretrained(
            str(weights), torch_dtype=torch.bfloat16, device_map={'': str(device)},
            local_files_only=True, attn_implementation='sdpa', low_cpu_mem_usage=True).eval()
        self.parameters = sum(parameter.numel() for parameter in self.backbone.parameters())
        if self.parameters < 20_000_000_000 or getattr(self.backbone, 'is_quantized', False):
            raise RuntimeError('Expected the original full, unquantized Qwen3.6-27B')
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        self.processor = AutoProcessor.from_pretrained(str(weights), local_files_only=True)
        self.processor.image_processor.size = {'shortest_edge': 224**2, 'longest_edge': 224**2}
        self.merge_size = self.backbone.config.vision_config.spatial_merge_size
        self.image_token_id = self.backbone.config.image_token_id
        self.info = {
            'backbone_scope': 'full_vlm', 'backbone_parameters': self.parameters,
            'backbone_weights': 'original unquantized BF16; frozen',
            'representation': 'final causal multimodal decoder hidden states pooled per image',
            'view_isolation': 'independent road and response conversations; no shared KV cache',
            'max_input_tokens': max_tokens, 'prompts': PROMPTS,
        }

    @torch.inference_mode()
    def encode_frames(self, frames, view):
        content = [{'type': 'text', 'text': PROMPTS[view]}]
        content.extend({'type': 'image'} for _ in frames)
        text = self.processor.apply_chat_template(
            [{'role': 'user', 'content': content}], tokenize=False,
            add_generation_prompt=False, enable_thinking=False)
        inputs = self.processor(text=[text], images=frames, return_tensors='pt').to(self.device)
        if inputs['input_ids'].shape[1] > self.max_tokens:
            raise RuntimeError('Input token budget exceeded; refusing silent frame/resolution reduction')
        if inputs['image_grid_thw'].shape[0] != len(frames):
            raise RuntimeError('The processor did not preserve every input frame')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            # Bypass only the vocabulary head. Both the vision tower and all
            # causal language-model layers participate in these representations.
            output = self.backbone.model(**inputs, use_cache=False, return_dict=True)
        features = pool_frame_tokens(output.last_hidden_state, inputs['input_ids'],
                                     self.image_token_id, inputs['image_grid_thw'], self.merge_size)
        if features.shape[0] != len(frames) or not torch.isfinite(features).all():
            raise RuntimeError('Invalid full-VLM frame representations')
        return features.cpu().to(torch.float16)
