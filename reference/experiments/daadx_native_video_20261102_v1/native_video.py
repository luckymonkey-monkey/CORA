"""Native video input, preserving the existing observation frames and their timestamps."""

import hashlib
import math
import random
from pathlib import Path

import numpy as np
import torch

from common import encoder_class, read_path


QUESTIONS = {
    'road': 'Describe the road motion and road demands relevant to the driver response. '
            'Consider straight driving, stopping, left turn, left lane change, right turn, '
            'right lane change, and U-turn. Base the representation only on the visible road video.',
    'cabin': 'Describe the visible driver motion, gaze and preparation relevant to straight driving, '
             'stopping, left turn, left lane change, right turn, right lane change, and U-turn. '
             'Base the representation only on the visible cabin video.',
}


def sample_positions(name, start, end, fps, count):
    if not math.isfinite(fps) or fps <= 0 or count <= 0:
        raise ValueError('Invalid original video header')
    begin = max(0, int((start - 4) * fps))
    finish = min(count, int((end + 1) * fps)) if end is not None else count
    if finish <= begin:
        raise ValueError('Empty original observation window')
    seed = int.from_bytes(hashlib.sha256((name + ':42').encode()).digest()[:4], 'big')
    rng = random.Random(seed)
    edges = np.linspace(begin, finish, 17)
    return [min(finish - 1, int(rng.uniform(edges[i], edges[i + 1]))) for i in range(16)]


def decode_with_metadata(path, name, timing):
    import cv2
    from transformers.video_utils import VideoMetadata
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError('Cannot decode an approved video member')
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        start, end = timing.get(Path(name).stem, (0, None))
        positions = sample_positions(name, start, end, fps, count)
        frames = []
        for position in positions:
            capture.set(cv2.CAP_PROP_POS_FRAMES, position)
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f'Cannot decode required frame {position}')
            frames.append(cv2.resize(frame, (224, 224), interpolation=cv2.INTER_LINEAR))
    finally:
        capture.release()
    bgr = torch.from_numpy(np.stack(frames).transpose(3, 0, 1, 2).copy()).float()
    metadata = VideoMetadata(total_num_frames=count, fps=fps, duration=count / fps,
                             frames_indices=positions)
    return bgr, metadata


def pool_video_tokens(hidden, input_ids, video_token_id, grid, merge_size):
    if hidden.shape[0] != 1 or input_ids.shape[0] != 1 or grid.shape != (1, 3):
        raise ValueError('One independent video conversation is required')
    temporal, height, width = grid[0].tolist()
    if temporal != 8 or height % merge_size or width % merge_size:
        raise ValueError('Expected eight native temporal blocks without hidden resampling')
    height, width = height // merge_size, width // merge_size
    if (height, width) != (7, 7):
        raise ValueError('Expected source frames at 224x224 resolution')
    selected = hidden[0][input_ids[0] == video_token_id].float()
    if len(selected) != temporal * height * width:
        raise ValueError('Native video placeholders and grid disagree')
    cells = selected.reshape(temporal, height, width, -1)
    y, x = height // 2, width // 2
    regions = (cells[:, :y, :x], cells[:, :y, x:], cells[:, y:, :x], cells[:, y:, x:])
    return torch.stack([cells.mean((1, 2)), *(region.mean((1, 2)) for region in regions)], dim=1)


class NativeVideoEncoder:
    def __init__(self, project, weights):
        self.base = encoder_class(project)(read_path(weights), torch.device('cuda'))
        self.processor = self.base.processor
        self.video_token_id = self.base.backbone.config.video_token_id
        if self.processor.video_processor.temporal_patch_size != 2:
            raise ValueError('Unexpected native temporal patch contract')

    @torch.inference_mode()
    def encode(self, bgr, metadata, view):
        if bgr.shape != (3, 16, 224, 224) or len(metadata.frames_indices) != 16:
            raise ValueError('Preserve exactly the original sixteen observation frames')
        rgb = bgr.flip(0).permute(1, 0, 2, 3).to(torch.uint8).contiguous()
        text = self.processor.apply_chat_template([{'role': 'user', 'content': [
                   {'type': 'video'}, {'type': 'text', 'text': QUESTIONS[view]}]}],
                   tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = self.processor(text=[text], videos=[rgb], video_metadata=[metadata],
                   do_sample_frames=False, do_resize=False, return_tensors='pt').to(self.base.device)
        grid = inputs['video_grid_thw']
        if grid.tolist() != [[8, 14, 14]] or inputs['input_ids'].shape[1] > self.base.max_tokens:
            raise ValueError('Native video changed the fixed frame/pixel/token budget')
        if 'pixel_values' in inputs or len(metadata.frames_indices) != 16:
            raise ValueError('Video input must preserve the configured frame sampling')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            hidden = self.base.backbone.model(**inputs, use_cache=False, return_dict=True).last_hidden_state
        regions = pool_video_tokens(hidden, inputs['input_ids'], self.video_token_id,
                                     grid, self.base.merge_size)
        last = int(inputs['attention_mask'][0].sum()) - 1
        readout = hidden[0, last].float()
        if not torch.isfinite(regions).all() or not torch.isfinite(readout).all():
            raise ValueError('Non-finite full-Qwen native video representations')
        receipt = {'video_grid_thw': grid.tolist(), 'input_tokens': inputs['input_ids'].shape[1],
                   'raw_frame_count': 16, 'latent_temporal_blocks': 8, 'pixels': [224, 224],
                   'source_fps': metadata.fps, 'source_frames': metadata.frames_indices,
                   'readout': 'final assistant-prefix hidden state, no generated reasoning',
                   'view': view, 'no_shared_conversation_or_kv': True}
        return regions.cpu().to(torch.float16), readout.cpu().to(torch.float16), receipt
