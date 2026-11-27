"""Four-rank native-video LoRA, train/validation only, with exact member accounting."""

import argparse
import contextlib
import datetime
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

from adapter_model import NativeAdapters, dependency, objective
from common import digest, load_inputs, read_path, write_new
from schedule import epoch_groups, frame_positions, ordered_predictions, warm_cosine


class HostPayloadModel(nn.Module):
    def __init__(self, spec, mode, device):
        super().__init__()
        self.native = NativeAdapters(spec, mode, device)

    def forward(self, payload):
        # NumPy host payloads must not be moved to CUDA before the video processor.
        road = torch.from_numpy(payload['road'])
        cabin = torch.from_numpy(payload['cabin'])
        return self.native(road, cabin, payload['road_meta'], payload['cabin_meta'])


class Reader:
    def __init__(self, spec, timing):
        self.timing = timing
        self.original = dependency(Path(spec['native_cache_source']) / 'native_video.py', 'native_reader')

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


def tensor_sha(model):
    value = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            value.update(name.encode())
            value.update(parameter.detach().cpu().float().numpy().tobytes())
    return value.hexdigest()


def synchronized_sha(model):
    hashes = [None] * dist.get_world_size()
    dist.all_gather_object(hashes, tensor_sha(model))
    if len(set(hashes)) != 1:
        raise RuntimeError('Trainable parameters diverged across ranks')
    return hashes[0]


def evaluate(model, reader, records, diagnostic=False):
    model.eval()
    local = []
    with torch.no_grad():
        for row in records[dist.get_rank()::dist.get_world_size()]:
            output = model(reader.decode(row))
            if not torch.isfinite(output['logits']).all():
                raise RuntimeError('Non-finite validation logits')
            local.append({'name': row['file_name'], 'label': int(row['maneuver']),
                          'gaze': int(row['gaze_eX']),
                          'probability': output['logits'].softmax(-1)[0].cpu().numpy(),
                          'expected': output['expected'].softmax(-1)[0].cpu().numpy(),
                          'observed': output['observed'].softmax(-1)[0].cpu().numpy()})
    shards = [None] * dist.get_world_size()
    dist.all_gather_object(shards, local)
    rows = ordered_predictions(shards, [row['file_name'] for row in records])
    if len(rows) != (5 if diagnostic else 285):
        raise RuntimeError('Unexpected validation cohort size')
    return rows


def train_epoch(ddp, reader, records, epoch, weight, optimizer, scheduler, diagnostic=False):
    ddp.train()
    rank, world = dist.get_rank(), dist.get_world_size()
    groups = epoch_groups(len(records), epoch, world=world)
    loss_sum = torch.zeros(2, dtype=torch.float64, device='cuda')
    updates, actual = 0, []
    started = time.monotonic()
    for group_index, group in enumerate(groups):
        optimizer.zero_grad(set_to_none=True)
        local = group['ranks'][rank]
        for micro, index in enumerate(local):
            row = records[0 if index is None else index]
            sync = contextlib.nullcontext() if micro == len(local) - 1 else ddp.no_sync()
            with sync:
                output = ddp(reader.decode(row, epoch))
                raw_loss = objective(output, torch.tensor([int(row['maneuver'])], device='cuda'),
                                     torch.tensor([int(row['gaze_eX'])], device='cuda'), weight)
                if not torch.isfinite(raw_loss):
                    raise RuntimeError('Non-finite distributed training loss, including padding')
                # DDP averages across ranks; pad positions forward/backward but add no loss.
                scale = 0 if index is None else world / group['real']
                (raw_loss * scale).backward()
            if index is not None:
                actual.append(row['file_name'])
                loss_sum[0] += raw_loss.detach().double()
                loss_sum[1] += 1
        missing = [name for name, p in ddp.module.named_parameters() if p.requires_grad and p.grad is None]
        if missing:
            raise RuntimeError('Unused trainable parameters: ' + ','.join(missing[:8]))
        norm = torch.nn.utils.clip_grad_norm_(ddp.parameters(), 5, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        updates += 1
        if rank == 0 and (group_index == 0 or (group_index + 1) % 10 == 0 or group_index + 1 == len(groups)):
            print(json.dumps({'epoch': epoch, 'global_update': group_index + 1,
                              'global_updates_per_epoch': len(groups), 'real_group_count': group['real'],
                              'seconds': time.monotonic() - started, 'grad_norm': float(norm),
                              'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
                              'diagnostic_only': diagnostic}), flush=True)
    seen = [None] * world
    dist.all_gather_object(seen, actual)
    flattened = [name for shard in seen for name in shard]
    if (len(flattened) != len(records) or len(set(flattened)) != len(records)
            or set(flattened) != {r['file_name'] for r in records}):
        raise RuntimeError('Training real members were duplicated or omitted')
    dist.all_reduce(loss_sum)
    if int(loss_sum[1]) != len(records):
        raise RuntimeError('Masked padding was counted as real training data')
    return {'loss': float(loss_sum[0] / loss_sum[1]), 'updates': updates,
            'real_members': len(flattened), 'seconds': time.monotonic() - started,
            'parameter_sha256': synchronized_sha(ddp.module)}


def cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(cpu_tree(item) for item in value)
    return value


def checkpoint(model, optimizer, scheduler, epoch, validation, path, spec_sha):
    local_rng = {'rank': dist.get_rank(), 'torch': torch.get_rng_state(),
                 'cuda': torch.cuda.get_rng_state(), 'numpy': np.random.get_state(),
                 'python': random.getstate()}
    states = [None] * dist.get_world_size()
    dist.all_gather_object(states, local_rng)
    if dist.get_rank() == 0:
        state = {'adapter': cpu_tree(get_peft_model_state_dict(model.native.backbone)),
                 'head': cpu_tree(model.native.head.state_dict()),
                 'optimizer': cpu_tree(optimizer.state_dict()), 'scheduler': scheduler.state_dict(),
                 'rng_per_rank': states, 'epoch': epoch, 'validation': validation,
                 'spec_sha256': spec_sha, 'test_evaluated': False}
        with path.open('xb') as handle:
            torch.save(state, handle)
    dist.barrier()


def restore_software(model, optimizer, scheduler, path, spec_sha):
    before = tensor_sha(model)
    # Clear in-memory adapter/head tensors before the checkpoint restore check.
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.zero_()
    saved = torch.load(path, map_location='cpu', weights_only=False)
    if saved['spec_sha256'] != spec_sha or saved['test_evaluated']:
        raise RuntimeError('Invalid diagnostic restore receipt')
    if set_peft_model_state_dict(model.native.backbone, saved['adapter']).unexpected_keys:
        raise RuntimeError('Unexpected adapter restore keys')
    model.native.head.load_state_dict(saved['head'])
    optimizer.load_state_dict(saved['optimizer'])
    scheduler.load_state_dict(saved['scheduler'])
    state = saved['rng_per_rank'][dist.get_rank()]
    torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state(state['cuda'])
    np.random.set_state(state['numpy'])
    random.setstate(state['python'])
    if synchronized_sha(model) != before:
        raise RuntimeError('Saved adapter/head tensors did not restore exactly')


def main(args):
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    if torch.cuda.device_count() != 4 or torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError('Require one node with four isolated RTX6000D GPUs')
    torch.cuda.set_per_process_memory_fraction(0.90, local_rank)
    dist.init_process_group('nccl', timeout=datetime.timedelta(minutes=30))
    try:
        run(args, local_rank)
    finally:
        dist.destroy_process_group()


def run(args, local_rank):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    spec_path = args.root / 'SPEC.json'
    spec, spec_sha = json.loads(spec_path.read_text()), digest(spec_path)
    configuration = spec['configuration']
    for name, expected in spec['source_sha256'].items():
        if digest(read_path(args.root / 'source_snapshot' / name)) != expected:
            raise RuntimeError('Sealed distributed source changed: ' + name)
    report, records, _, timing = load_inputs(Path(spec['project']))
    if report['retained_members_sha256'] != spec['members_sha256']:
        raise RuntimeError('Approved author cohort changed')
    train, val = ([row for row in records if row['split'] == split] for split in ('train', 'val'))
    if [len(train), len(val)] != [994, 285]:
        raise RuntimeError('Unexpected available supplement sizes')
    if args.diagnostic:
        train, val, mode, epochs = train[:18], val[:5], 'joint_cora', 1
        directory = args.root / 'workers' / args.worker / 'diagnostic'
    else:
        mode, epochs = args.mode, configuration['epochs']
        if mode not in configuration['modes']:
            raise RuntimeError('Undeclared formal comparison')
        claim = json.loads((args.root / 'claims' / (mode + '.json')).read_text())
        if claim['worker'] != args.worker or not (args.root / 'workers' / args.worker / 'DDP_SMOKE_COMPLETE.json').is_file():
            raise RuntimeError('No owned claim or actual four-GPU smoke')
        directory = args.root / 'runs' / mode
    if dist.get_rank() == 0:
        directory.mkdir(parents=True, exist_ok=False)
        write_new(directory / 'config.json', {'mode': mode, 'epochs': epochs, 'spec_sha256': spec_sha,
                  'train_count': len(train), 'validation_count': len(val), 'test_count': 0,
                  'diagnostic_only': args.diagnostic, 'world_size': dist.get_world_size(),
                  'global_batch_size': 16, 'microbatch': 1, 'historical_test_visible': True,
                  'selection': 'validation accuracy then lower NLL', 'configuration': configuration})
    dist.barrier()
    model = HostPayloadModel(spec, mode, torch.device('cuda', local_rank))
    initial = {name: p.detach().cpu().clone() for name, p in model.native.backbone.named_parameters()
               if p.requires_grad} if args.diagnostic else None
    ddp = DDP(model, device_ids=[local_rank], broadcast_buffers=False, find_unused_parameters=False)
    synchronized_sha(model)
    optimizer = torch.optim.AdamW([
        {'params': [p for p in model.native.backbone.parameters() if p.requires_grad], 'lr': 2e-5},
        {'params': model.native.head.parameters(), 'lr': 3e-5}], weight_decay=0.05)
    total_updates = epochs * math.ceil(len(train) / 16)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda update: warm_cosine(update, total_updates))
    counts = np.bincount([int(row['maneuver']) for row in records if row['split'] == 'train'], minlength=7)
    weight = 1 / np.sqrt(counts)
    weight /= (weight * counts).sum() / counts.sum()
    weight = torch.tensor(weight, device='cuda', dtype=torch.float32)
    reader = Reader(spec, timing)
    torch.manual_seed(42 + dist.get_rank())
    np.random.seed(42 + dist.get_rank())
    random.seed(42 + dist.get_rank())
    best, selected = (-1, -float('inf')), None
    for epoch in range(1, epochs + 1):
        started = time.monotonic()
        training = train_epoch(ddp, reader, train, epoch, weight, optimizer, scheduler, args.diagnostic)
        rows = evaluate(model, reader, val, args.diagnostic)
        if args.diagnostic:
            software_path = directory / 'software_state.pt'
            checkpoint(model, optimizer, scheduler, epoch, None, software_path, spec_sha)
            restore_software(model, optimizer, scheduler, software_path, spec_sha)
            reloaded = evaluate(model, reader, val, True)
            if any(not np.array_equal(a['probability'], b['probability']) for a, b in zip(rows, reloaded)):
                raise RuntimeError('Actual predictions changed after four-rank save/reload')
            current = dict(model.native.backbone.named_parameters())
            changed = {group: sum(not torch.equal(value, current[name].detach().cpu())
                         for name, value in initial.items() if fragment in name)
                       for group, fragment in [('vision', '.visual.'), ('decoder', '.language_model.')]}
            if min(changed.values()) <= 0:
                raise RuntimeError('Vision and decoder must both update in the actual four-rank run')
            if dist.get_rank() == 0:
                write_new(args.root / 'workers' / args.worker / 'DDP_SMOKE_COMPLETE.json', {
                    'spec_sha256': spec_sha, 'world_size': 4, 'backend': 'nccl',
                    'train_real_members': 18, 'validation_real_members': 5, 'test_members': 0,
                    'optimizer_updates': training['updates'], 'real_groups': [16, 2],
                    'padding_slots_in_last_group': 14, 'grad_scale': 'world / real_group_count',
                    'ragged_validation_shards': [2, 1, 1, 1], 'exact_members_once': True,
                    'synchronized_parameter_sha256': training['parameter_sha256'],
                    'changed_adapter_tensors': changed, 'checkpoint_restored': True,
                    'diagnostic_only': True, 'formal_metrics': False,
                    'seconds': time.monotonic() - started,
                    'peak_allocated_gib_rank0': torch.cuda.max_memory_allocated() / 2**30})
            return
        sys.path.insert(0, str(read_path(Path(spec['project']) / 'experiments/daadx_qwen_fusion_20261030_v1')))
        from train import metrics
        labels = np.array([row['label'] for row in rows])
        probabilities = np.stack([row['probability'] for row in rows])
        validation = metrics(labels, probabilities)
        key = (validation['accuracy'], -validation['nll'])
        path = directory / f'epoch_{epoch:03d}.pt'
        if key > best or epoch % 5 == 0 or epoch == epochs:
            checkpoint(model, optimizer, scheduler, epoch, validation, path, spec_sha)
        if key > best:
            best = key
            selected = {'checkpoint': str(path), 'epoch': epoch, 'validation': validation}
        if dist.get_rank() == 0:
            prediction = directory / f'validation_epoch_{epoch:03d}.npz'
            with prediction.open('xb') as handle:
                np.savez_compressed(handle, names=np.array([row['name'] for row in rows]), labels=labels,
                    probabilities=probabilities, gaze=np.array([row['gaze'] for row in rows]),
                    expected=np.stack([row['expected'] for row in rows]),
                    observed=np.stack([row['observed'] for row in rows]))
            record = {'epoch': epoch, 'train_loss': training['loss'], 'validation': validation,
                      'epoch_seconds': time.monotonic() - started, 'training': training,
                      'peak_allocated_gib_rank0': torch.cuda.max_memory_allocated() / 2**30}
            with (directory / 'history.jsonl').open('a') as handle:
                handle.write(json.dumps(record) + '\n')
            print(json.dumps(record), flush=True)
        dist.barrier()
    if dist.get_rank() == 0:
        write_new(directory / 'TRAINING_COMPLETE.json', {**selected, 'mode': mode,
                  'checkpoint_sha256': digest(selected['checkpoint']), 'spec_sha256': spec_sha,
                  'epochs': epochs, 'test_evaluated': False, 'full_official_reproduction': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--worker', required=True)
    parser.add_argument('--mode', choices=['direct_fusion', 'semantic_cora', 'joint_fusion', 'joint_cora'])
    parser.add_argument('--diagnostic', action='store_true')
    arguments = parser.parse_args()
    try:
        main(arguments)
    except Exception as exc:
        directory = arguments.root / 'workers' / arguments.worker
        if directory.is_dir():
            path = directory / ('FAILURE_rank_' + os.environ.get('RANK', 'unknown') + '_' +
                                ('smoke' if arguments.diagnostic else str(arguments.mode)) + '.json')
            if not path.exists():
                write_new(path, {'type': type(exc).__name__, 'message': str(exc)[:2000],
                                'automatic_retry': False, 'test_evaluated': False})
        raise
