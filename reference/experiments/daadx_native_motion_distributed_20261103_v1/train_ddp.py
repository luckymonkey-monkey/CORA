"""Paired native-grid Qwen/motion adaptation with two-process four-rank smoke."""

import argparse
import contextlib
import datetime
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
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

from common import digest, load_inputs, read_path, write_new
from motion_head import objective
from raw_model import NativeMotionRaw
from reader import Reader
from schedule import epoch_groups, ordered_predictions, warm_cosine
from state import agree, parameters_sha, restore, save, tree_sha


class HostPayloadModel(nn.Module):
    def __init__(self, spec, mode, device):
        super().__init__()
        self.native = NativeMotionRaw(spec['parent_spec'], read_path(spec['parent']), mode, device)

    def forward(self, payload):
        return self.native(torch.from_numpy(payload['road']), torch.from_numpy(payload['cabin']),
                           payload['road_meta'], payload['cabin_meta'])


def evaluate(model, reader, records):
    model.eval()
    local = []
    with torch.no_grad():
        for row in records[dist.get_rank()::dist.get_world_size()]:
            output = model(reader.decode(row))
            if any(not torch.isfinite(output[k]).all() for k in ('logits', 'expected', 'observed')):
                raise RuntimeError('Non-finite validation output')
            local.append({'name': row['file_name'], 'label': int(row['maneuver']),
                          'gaze': int(row['gaze_eX']),
                          'probability': output['logits'].softmax(-1)[0].cpu().numpy(),
                          'expected': output['expected'].softmax(-1)[0].cpu().numpy(),
                          'observed': output['observed'].softmax(-1)[0].cpu().numpy()})
    shards = [None] * dist.get_world_size()
    dist.all_gather_object(shards, local)
    return ordered_predictions(shards, [r['file_name'] for r in records])


def predictions(path, rows):
    with path.open('xb') as handle:
        np.savez_compressed(handle, names=np.array([r['name'] for r in rows]),
            labels=np.array([r['label'] for r in rows]), gaze=np.array([r['gaze'] for r in rows]),
            probabilities=np.stack([r['probability'] for r in rows]),
            expected=np.stack([r['expected'] for r in rows]), observed=np.stack([r['observed'] for r in rows]))


def train_epoch(ddp, reader, records, epoch, weight, optimizer, scheduler, diagnostic):
    ddp.train()
    raw = ddp.module.native
    if raw.motion.training or any(module.training for module in raw.motion.modules()):
        raise RuntimeError('Frozen I3D/BN/dropout entered training mode')
    rank, world = dist.get_rank(), dist.get_world_size()
    groups = epoch_groups(len(records), epoch, world=world)
    loss_sum = torch.zeros(2, dtype=torch.float64, device='cuda')
    actual, grid = [], []
    started = time.monotonic()
    for number, group in enumerate(groups):
        optimizer.zero_grad(set_to_none=True)
        local = group['ranks'][rank]
        for micro, index in enumerate(local):
            row = records[0 if index is None else index]
            sync = contextlib.nullcontext() if micro == len(local) - 1 else ddp.no_sync()
            with sync:
                output = ddp(reader.decode(row, epoch))
                loss = objective(output, torch.tensor([int(row['maneuver'])], device='cuda'),
                                 torch.tensor([int(row['gaze_eX'])], device='cuda'), weight)
                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite training or padding loss')
                # DDP averages ranks. Every padding slot participates with exactly zero loss.
                scale = 0 if index is None else world / group['real']
                (loss * scale).backward()
            if index is not None:
                actual.append(row['file_name'])
                loss_sum[0] += loss.detach().double()
                loss_sum[1] += 1
                if diagnostic:
                    norms = dict(raw.grid_grad_norm)
                    if any(not math.isfinite(norms.get(view, 0)) or norms.get(view, 0) <= 0
                           for view in ('road', 'cabin')):
                        raise RuntimeError('Actual native grid did not receive finite nonzero gradients')
                    grid.append(norms)
        missing = [n for n, p in ddp.module.named_parameters() if p.requires_grad and p.grad is None]
        if missing:
            raise RuntimeError('Unused trainable tensors: ' + ','.join(missing[:8]))
        norm = torch.nn.utils.clip_grad_norm_(ddp.parameters(), 5, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if rank == 0 and (number == 0 or (number + 1) % 10 == 0 or number + 1 == len(groups)):
            print(json.dumps({'epoch': epoch, 'global_update': number + 1,
                  'global_updates_per_epoch': len(groups), 'real_group_count': group['real'],
                  'seconds': time.monotonic() - started, 'grad_norm': float(norm),
                  'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
                  'diagnostic_only': diagnostic}), flush=True)
    seen = [None] * world
    dist.all_gather_object(seen, actual)
    flattened = [name for shard in seen for name in shard]
    if (len(flattened) != len(records) or len(set(flattened)) != len(records)
            or set(flattened) != {r['file_name'] for r in records}):
        raise RuntimeError('Real training membership changed or padding was counted')
    dist.all_reduce(loss_sum)
    if int(loss_sum[1]) != len(records):
        raise RuntimeError('Training loss count includes padding')
    return {'loss': float(loss_sum[0] / loss_sum[1]), 'updates': len(groups),
            'real_members': len(flattened), 'real_groups': [g['real'] for g in groups],
            'seconds': time.monotonic() - started,
            'parameter_sha256': agree(parameters_sha(ddp.module), 'Post-training parameters'),
            'native_grid_gradient_records_local': grid}


def validate_spec(root):
    spec = json.loads((root / 'SPEC.json').read_text())
    if spec['test_enabled'] or spec['seed'] != 42 or spec['epochs'] != 20:
        raise RuntimeError('Unexpected evaluation/training protocol')
    for name, expected in spec['source_sha256'].items():
        if digest(read_path(root / 'source_snapshot' / name)) != expected:
            raise RuntimeError('Sealed DDP source changed: ' + name)
    for path, expected in spec['binding_sha256'].items():
        if digest(read_path(path)) != expected:
            raise RuntimeError('Upstream gate or common initialization changed')
    parent = spec['parent_spec']
    for name, expected in parent['source_sha256'].items():
        if digest(read_path(Path(spec['parent']) / 'source_snapshot' / name)) != expected:
            raise RuntimeError('Sealed upstream source changed')
    return spec


def optimizer_for(model, steps):
    optimizer = torch.optim.AdamW([
        {'params': [p for p in model.native.backbone.parameters() if p.requires_grad], 'lr': 2e-5},
        {'params': model.native.head.parameters(), 'lr': 3e-5}], weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: warm_cosine(step, steps))
    return optimizer, scheduler


def run(args, local_rank):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    rank = dist.get_rank()
    spec = validate_spec(args.root)
    spec_sha = digest(args.root / 'SPEC.json')
    report, records, _, timing = load_inputs(Path(spec['project']))
    if report['retained_members_sha256'] != spec['members_sha256']:
        raise RuntimeError('Approved cohort changed')
    train, val = ([r for r in records if r['split'] == split] for split in ('train', 'val'))
    if [len(train), len(val)] != [994, 285] or args.mode not in spec['modes']:
        raise RuntimeError('Unexpected cohort or mode')
    worker = args.root / 'workers' / args.mode
    diagnostic = args.phase != 'formal'
    if diagnostic:
        train, val, epochs = train[:18], val[:5], 1
        directory = worker / 'diagnostic'
        if args.phase == 'smoke_train' and rank == 0:
            directory.mkdir(exist_ok=False)
    else:
        gate = worker / 'DDP_SMOKE_COMPLETE.json'
        passed = json.loads(gate.read_text())
        if (passed['spec_sha256'] != spec_sha or passed['mode'] != args.mode
                or not passed['cold_process_restoration'] or passed['world_size'] != 4):
            raise RuntimeError('This mode has not passed its own real four-rank cold restore')
        epochs = spec['epochs']
        directory = args.root / 'runs' / args.mode
        if rank == 0:
            directory.mkdir(exist_ok=False)
    if args.phase == 'cold_replay':
        saved_gate = json.loads((worker / 'DDP_TRAIN_SAVE_COMPLETE.json').read_text())
        if (saved_gate['spec_sha256'] != spec_sha or saved_gate['mode'] != args.mode
                or digest(directory / 'software_state.pt') != saved_gate['checkpoint_sha256']):
            raise RuntimeError('No exact first-phase saved checkpoint')
    if rank == 0:
        write_new(directory / (args.phase + '_config.json'), {
            'mode': args.mode, 'phase': args.phase, 'spec_sha256': spec_sha,
            'train_count': len(train) if args.phase != 'cold_replay' else 0,
            'validation_count': len(val), 'test_count': 0, 'world_size': 4,
            'epochs': epochs, 'initialization': spec['formal_initialization'],
            'diagnostic_only': diagnostic, 'new_process_pid_rank0': os.getpid()})
    dist.barrier()
    model = HostPayloadModel(spec, args.mode, torch.device('cuda', local_rank))
    raw = model.native
    frozen = agree(tree_sha(raw.motion.state_dict()), 'Initial frozen I3D')
    norm_initial = agree(tree_sha(raw.norm.state_dict()), 'Initial train normalization')
    fresh_adapter = {n: p.detach().cpu().clone() for n, p in raw.backbone.named_parameters() if p.requires_grad}
    if any(bool(p.abs().sum()) for n, p in fresh_adapter.items() if '.lora_B.' in n):
        raise RuntimeError('Formal/smoke constructor did not start with fresh LoRA B=0')
    initial_head = tree_sha(raw.head.state_dict())
    ddp = DDP(model, device_ids=[local_rank], broadcast_buffers=False, find_unused_parameters=False)
    agree(parameters_sha(model), 'Fresh initial parameters')
    optimizer, scheduler = optimizer_for(model, epochs * math.ceil(len(train) / 16))
    reader = Reader(spec['parent_spec']['upstream_spec'], timing)
    if args.phase == 'cold_replay':
        state = restore(model, optimizer, scheduler, directory / 'software_state.pt', spec_sha, args.mode)
        rows = evaluate(model, reader, val)
        with np.load(directory / 'validation_before_reload.npz', allow_pickle=False) as before:
            if (not np.array_equal(before['names'], np.array([r['name'] for r in rows]))
                    or not np.array_equal(before['labels'], np.array([r['label'] for r in rows]))
                    or not np.array_equal(before['gaze'], np.array([r['gaze'] for r in rows]))):
                raise RuntimeError('Cold replay identities/targets changed')
            errors = {field: float(np.max(np.abs(before[field] - np.stack([r[key] for r in rows]))))
                      for field, key in [('probabilities', 'probability'), ('expected', 'expected'), ('observed', 'observed')]}
            if max(errors.values()) > spec['probability_tolerance']:
                raise RuntimeError('Cold four-rank prediction replay changed')
        if tree_sha(raw.motion.state_dict()) != frozen or tree_sha(raw.norm.state_dict()) != norm_initial:
            raise RuntimeError('Frozen motion or normalization drifted')
        if rank == 0:
            predictions(directory / 'validation_cold_replay.npz', rows)
            write_new(worker / 'DDP_SMOKE_COMPLETE.json', {
                **saved_gate, 'backend': 'nccl', 'world_size': 4,
                'cold_process_restoration': True, 'probability_max_abs_errors': errors,
                'optimizer_scheduler_norm_rank_rng_restored': True,
                'frozen_motion_parameters_and_buffers_unchanged': True,
                'single_large_replica_per_rank': True,
                'cold_process_pid_rank0': os.getpid(), 'new_training_steps_in_cold_phase': 0,
                'test_evaluated': False, 'formal_training_started': False,
                'peak_allocated_gib_rank0': torch.cuda.max_memory_allocated() / 2**30})
        return
    torch.manual_seed(42 + rank)
    np.random.seed(42 + rank)
    random.seed(42 + rank)
    counts = np.bincount([int(r['maneuver']) for r in records if r['split'] == 'train'], minlength=7)
    weights = 1 / np.sqrt(counts)
    weights /= (weights * counts).sum() / counts.sum()
    weight = torch.tensor(weights, device='cuda', dtype=torch.float32)
    best, selected = (-1, -float('inf')), None
    if rank == 0:
        write_new(directory / 'FRESH_INITIALIZATION.json', {
            'common_warm_sha256': spec['binding_sha256'][str(Path(spec['parent']) / 'WARM_SELECTION_LOCK.json')],
            'initial_head_sha256': initial_head, 'all_lora_B_zero': True,
            'diagnostic_weights_loaded': False, 'mode': args.mode, 'spec_sha256': spec_sha})
    for epoch in range(1, epochs + 1):
        started = time.monotonic()
        training = train_epoch(ddp, reader, train, epoch, weight, optimizer, scheduler, diagnostic)
        rows = evaluate(model, reader, val)
        motion_now = agree(tree_sha(raw.motion.state_dict()), 'Current frozen I3D')
        if motion_now != frozen or tree_sha(raw.norm.state_dict()) != norm_initial:
            raise RuntimeError('Frozen I3D parameters/buffers or normalization changed')
        if diagnostic:
            current = dict(raw.backbone.named_parameters())
            changed = {family: sum(not torch.equal(old, current[name].detach().cpu())
                       for name, old in fresh_adapter.items() if fragment in name)
                       for family, fragment in [('vision', '.visual.'), ('decoder', '.language_model.')]}
            changed = agree(changed, 'Changed adapter counts')
            if min(changed.values()) <= 0 or tree_sha(raw.head.state_dict()) == initial_head:
                raise RuntimeError('New four-rank path did not update vision/decoder/head')
            if rank == 0:
                predictions(directory / 'validation_before_reload.npz', rows)
            signatures = save(model, optimizer, scheduler, directory / 'software_state.pt',
                              spec_sha, args.mode, epoch, None, True)
            all_grids = [None] * dist.get_world_size()
            dist.all_gather_object(all_grids, training['native_grid_gradient_records_local'])
            if rank == 0:
                write_new(worker / 'DDP_TRAIN_SAVE_COMPLETE.json', {
                    'spec_sha256': spec_sha, 'mode': args.mode, 'world_size': 4, 'backend': 'nccl',
                    'train_real_members': 18, 'validation_real_members': 5, 'test_members': 0,
                    'optimizer_updates': training['updates'], 'real_groups': training['real_groups'],
                    'padding_slots_in_last_group': 14, 'grad_scale': 'world / real_group_count',
                    'ragged_validation_shards': [2, 1, 1, 1], 'exact_members_once': True,
                    'changed_adapter_tensors': changed, 'head_changed': True,
                    'native_grid_gradient_records_per_rank': all_grids,
                    'checkpoint_sha256': digest(directory / 'software_state.pt'),
                    'synchronized_state': signatures, 'diagnostic_only': True,
                    'train_process_pid_rank0': os.getpid(),
                    'cold_process_restoration': False, 'formal_metrics': False,
                    'test_evaluated': False, 'seconds': time.monotonic() - started})
            return
        sys.path.insert(0, str(read_path(Path(spec['project']) / 'experiments/daadx_qwen_fusion_20261030_v1')))
        from train import metrics
        labels = np.array([r['label'] for r in rows])
        validation = metrics(labels, np.stack([r['probability'] for r in rows]))
        key = (validation['accuracy'], -validation['nll'])
        path = directory / f'epoch_{epoch:03d}.pt'
        if key > best or epoch % 5 == 0 or epoch == epochs:
            save(model, optimizer, scheduler, path, spec_sha, args.mode, epoch, validation, False)
        if key > best:
            best = key
            selected = {'checkpoint': str(path), 'epoch': epoch, 'validation': validation}
        if rank == 0:
            predictions(directory / f'validation_epoch_{epoch:03d}.npz', rows)
            record = {'epoch': epoch, 'train_loss': training['loss'], 'validation': validation,
                      'epoch_seconds': time.monotonic() - started, 'training': training,
                      'peak_allocated_gib_rank0': torch.cuda.max_memory_allocated() / 2**30}
            with (directory / 'history.jsonl').open('a') as handle:
                handle.write(json.dumps(record) + '\n')
            print(json.dumps(record), flush=True)
        dist.barrier()
    if rank == 0:
        write_new(directory / 'TRAINING_COMPLETE.json', {**selected, 'mode': args.mode,
            'checkpoint_sha256': digest(selected['checkpoint']), 'spec_sha256': spec_sha,
            'epochs': epochs, 'test_evaluated': False, 'full_official_reproduction': False,
            'historical_test_already_consumed': True, 'goal_complete': False})


def main(args):
    local = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    if (torch.cuda.device_count() != 4 or torch.cuda.get_device_capability() != (12, 0)
            or torch.cuda.get_device_properties(local).total_memory < 80 * 2**30):
        raise RuntimeError('Require four isolated RTX6000D SM120/84G GPUs')
    torch.cuda.set_per_process_memory_fraction(0.90, local)
    dist.init_process_group('nccl', timeout=datetime.timedelta(minutes=30))
    try:
        run(args, local)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--mode', choices=['motion_direct', 'motion_cross'], required=True)
    parser.add_argument('--phase', choices=['smoke_train', 'cold_replay', 'formal'], required=True)
    arguments = parser.parse_args()
    try:
        main(arguments)
    except BaseException as error:
        directory = arguments.root / 'workers' / arguments.mode
        if directory.is_dir():
            path = directory / ('FAILURE_' + arguments.phase + '_rank_' + os.environ.get('RANK', 'unknown') + '.json')
            if not path.exists():
                write_new(path, {'type': type(error).__name__, 'message': str(error)[:2000],
                                'automatic_retry': False, 'test_evaluated': False})
        raise
