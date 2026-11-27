"""Original approved raw-video reader with unchanged UUID/epoch frame sampling."""

from pathlib import Path

import numpy as np

from raw_model import dependency
from schedule import frame_positions


class Reader:
    def __init__(self, upstream_spec, timing):
        self.timing = timing
        self.original = dependency(Path(upstream_spec['native_cache_source']) / 'native_video.py',
                                   'native_motion_ddp_reader')

    def decode(self, row, epoch=None):
        import cv2
        from transformers.video_utils import VideoMetadata
        payload = {}
        for view in ('road', 'cabin'):
            if epoch is None:
                tensor, metadata = self.original.decode_with_metadata(
                    row['paths'][view], row['file_name'], self.timing)
                payload[view], payload[view + '_meta'] = tensor.numpy(), metadata
                continue
            capture = cv2.VideoCapture(row['paths'][view])
            if not capture.isOpened():
                raise RuntimeError('Cannot open approved training video')
            try:
                fps = capture.get(cv2.CAP_PROP_FPS)
                count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                start, end = self.timing.get(Path(row['file_name']).stem, (0, None))
                positions = frame_positions(row['file_name'], start, end, fps, count, epoch)
                frames = []
                for position in positions:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, position)
                    ok, frame = capture.read()
                    if not ok:
                        raise RuntimeError('Cannot read approved jittered training frame')
                    frames.append(cv2.resize(frame, (224, 224), interpolation=cv2.INTER_LINEAR))
            finally:
                capture.release()
            payload[view] = np.stack(frames).transpose(3, 0, 1, 2).astype(np.float32)
            payload[view + '_meta'] = VideoMetadata(total_num_frames=count, fps=fps,
                duration=count / fps, frames_indices=positions)
        return payload
