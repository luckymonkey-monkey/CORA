"""One common native-motion warm head; train/validation only, no raw extraction."""

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from common import digest, load_inputs, read_path, write_new
from motion_head import CommonStem, MotionPair, MODES, counts, objective


def prepare(project, root):
    root.mkdir(parents=True, exist_ok=False)
    snapshot = root / 'source_snapshot'
    snapshot.mkdir()
    for source in Path(__file__).parent.glob('*.py'):
        shutil.copy2(source, snapshot / source.name)
    upstream = project / 'outputs/public_bench/daadx_native_distributed_20261102_v1'
    upstream_spec = json.loads((upstream / 'SPEC.json').read_text())
    cache = project / 'outputs/public_bench/daadx_native_video_20261102_v1'
    motion = project / 'outputs/public_bench/daadx_motion_qwen_20261103_v1'
    baseline = project / 'outputs/public_bench/daadx_available_runs_20261029_v1/i3d_road'
    i3d = json.loads((baseline / 'config.json').read_text())
    i3d_checkpoint = json.loads((baseline / 'results.json').read_text())['selected_checkpoint']
    plan_document = project / 'docs/process/47_NATIVE_TEMPORAL_MOTION_ADAPTATION_20261103.md'
    shutil.copy2(plan_document, root / 'RESEARCH_PLAN.md')
    cache_files = [cache / 'cache' / name for name in ('regions.npy', 'readouts.npy', 'targets.npz')]
    inputs = [upstream / 'SPEC.json', cache / 'EXTRACTION_COMPLETE.json', motion / 'PLAN.json',
              motion / 'motion_train_val.npz', Path(i3d_checkpoint), Path(i3d['weights']),
              Path(i3d['i3d_source']), project / 'experiments/daadx_available_20261029_v1/models.py']
    spec = {'project': str(project), 'root': str(root), 'seed': 42,
            'scope': upstream_spec['scope'], 'members_sha256': upstream_spec['members_sha256'],
            'counts': {'train': 994, 'val': 285}, 'missing_pairs': 139,
            'test_enabled': False, 'full_official_reproduction': False,
            'upstream_spec': upstream_spec, 'upstream_adapter_source': str(upstream / 'source_snapshot'),
            'native_cache': str(cache / 'cache'), 'motion_cache': str(motion / 'motion_train_val.npz'),
            'i3d_config': i3d, 'i3d_checkpoint': i3d_checkpoint,
            'head_counts': counts(), 'modes': MODES, 'warm_epochs': 100, 'full_epochs': 20,
            'normalization_scale_floor': 0.01,
            'warm_recipe': {'batch': 32, 'lr': 0.0003, 'weight_decay': 0.01, 'gaze_aux': 0.2},
            'full_recipe': {'global_batch': 16, 'microbatch': 1, 'gpus_per_worker': 4,
                            'adapter_lr': 0.00002, 'head_lr': 0.00003, 'weight_decay': 0.05},
            'native_cache_stat': {str(p): {'size': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns}
                                  for p in cache_files},
            'input_sha256': {str(p): digest(p) for p in inputs},
            'source_sha256': {p.name: digest(p) for p in snapshot.glob('*.py')},
            'plan_document_sha256': digest(root / 'RESEARCH_PLAN.md'),
            'raw_training_not_started': True, 'historical_test_already_visible': True}
    write_new(root / 'SPEC.json', spec)
    print(json.dumps({'prepared': str(root), 'head_counts': spec['head_counts'], 'test_enabled': False}), flush=True)


def load_spec(root, validate_native_cache=True):
    spec = json.loads((root / 'SPEC.json').read_text())
    for name, value in spec['source_sha256'].items():
        if digest(root / 'source_snapshot' / name) != value:
            raise RuntimeError('Sealed source changed: ' + name)
    if digest(root / 'RESEARCH_PLAN.md') != spec['plan_document_sha256']:
        raise RuntimeError('Sealed plan changed')
    if validate_native_cache:
        for path, metadata in spec['native_cache_stat'].items():
            stat = read_path(path).stat()
            if (stat.st_size, stat.st_mtime_ns) != (metadata['size'], metadata['mtime_ns']):
                raise RuntimeError('Existing native cache changed')
    return spec


def gpu_preflight(full=False):
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if visible not in ('0', '1'):
        raise RuntimeError('Exactly one verified LES GPU is required')
    text = subprocess.check_output(['nvidia-smi', '-i', visible, '--query-gpu=memory.used,memory.free',
                                    '--format=csv,noheader,nounits'], text=True)
    used, free = [int(value.strip()) for value in text.split(',')]
    if used > 1024 or free < (70000 if full else 8192):
        raise RuntimeError('Available GPU memory is below the required threshold')


def cached_data(spec):
    native = read_path(spec['native_cache'])
    with np.load(read_path(spec['motion_cache']), allow_pickle=False) as handle:
        motion = {k: handle[k] for k in handle.files}
    if (len(motion['names']) != 1279 or set(motion['splits'].tolist()) != {'train', 'val'}
            or int((motion['splits'] == 'train').sum()) != 994
            or int((motion['splits'] == 'val').sum()) != 285):
        raise RuntimeError('Exact existing train/validation motion cache required')
    with np.load(native / 'targets.npz', allow_pickle=False) as targets:
        index = {str(n): i for i, n in enumerate(targets['names'])}
        positions = np.asarray([index[str(n)] for n in motion['names']])
        for key in ('splits', 'labels', 'gaze'):
            if not np.array_equal(targets[key][positions], motion[key]):
                raise RuntimeError('Native/motion paired identities or labels changed')
    region = np.load(native / 'regions.npy', mmap_mode='r', allow_pickle=False)
    terminal = np.load(native / 'readouts.npy', mmap_mode='r', allow_pickle=False)
    if region.shape != (1427, 8, 2, 5, 5120) or terminal.shape != (1427, 2, 5120):
        raise RuntimeError('Native temporal/camera contract changed')
    arrays = [motion['motion4'].astype(np.float32), motion['motion5'].astype(np.float32)]
    for camera in (0, 1):
        grid = region[positions, :, camera].reshape(1279, 40, 5120)
        values = np.concatenate((grid, terminal[positions, camera, None]), 1).astype(np.float32)
        arrays.append(values)
    statistics = {}
    train = motion['splits'] == 'train'
    for i, (key, value) in enumerate(zip(('motion4', 'motion5', 'road', 'cabin'), arrays)):
        center = value[train].mean((0, 1))
        scale = np.maximum(value[train].std((0, 1)), 0.01)
        statistics[key + '_center'], statistics[key + '_scale'] = center, scale
        arrays[i] = (value - center) / scale
        if not np.isfinite(arrays[i]).all():
            raise RuntimeError('Nonfinite normalized native/motion cache')
    return arrays, motion, statistics


@torch.no_grad()
def evaluate(model, loader):
    from train_i3d_controls import metrics
    model.eval()
    labels, probabilities = [], []
    for batch in loader:
        output = model(*(x.cuda() for x in batch[:4]))
        probabilities.extend(output['logits'].softmax(-1).cpu().numpy())
        labels.extend(batch[4].tolist())
    return metrics(labels, probabilities), np.asarray(labels), np.asarray(probabilities)


def real_head_checks(root, arrays, motion):
    ix = np.concatenate((np.flatnonzero(motion['splits'] == 'train')[:2],
                         np.flatnonzero(motion['splits'] == 'val')[:5]))
    x = [torch.from_numpy(value[ix[:2]]).cuda() for value in arrays]
    y, gaze = [torch.from_numpy(motion[key][ix[:2]]).cuda() for key in ('labels', 'gaze')]
    checks = []
    diagnostic = root / 'head_diagnostic'
    diagnostic.mkdir(exist_ok=False)
    for mode in ('common', *MODES):
        torch.manual_seed(42)
        model = (CommonStem() if mode == 'common' else MotionPair(mode)).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.01)
        loss = objective(model(*x), y, gaze)
        loss.backward()
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise RuntimeError('Unused or nonfinite head gradient')
        optimizer.step()
        model.eval()
        with torch.no_grad():
            before = model(*x)
            changed = list(x)
            changed[3] = changed[3].flip(0)
            torch.testing.assert_close(before['expected'], model(*changed)['expected'], rtol=0, atol=0)
        file = diagnostic / (mode + '.pt')
        torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict()}, file)
        target = before['logits'].detach().cpu()
        del before, model, optimizer, loss
        torch.cuda.empty_cache()
        restored = (CommonStem() if mode == 'common' else MotionPair(mode)).cuda().eval()
        restored.load_state_dict(torch.load(file, map_location='cpu', weights_only=False)['model'])
        with torch.no_grad():
            error = float((restored(*x)['logits'].cpu() - target).abs().max())
            val_count = 0
            for start in range(2, 7, 2):
                val_x = [torch.from_numpy(value[ix[start:start + 2]]).cuda() for value in arrays]
                assert torch.isfinite(restored(*val_x)['logits']).all()
                val_count += len(val_x[0])
        if error != 0 or val_count != 5:
            raise RuntimeError('Head reload or ragged validation failed')
        checks.append({'mode': mode, 'save_reload_error': error, 'real_train': 2, 'real_val': 5, 'real_test': 0})
        del restored
    write_new(root / 'HEAD_SMOKE_COMPLETE.json', {'checks': checks, 'diagnostic_only': True,
              'spec_sha256': digest(root / 'SPEC.json'), 'peak_gpu_gib': torch.cuda.max_memory_allocated() / 2**30})


def warm(root):
    spec = load_spec(root)
    gpu_preflight()
    report, records, _, _ = load_inputs(Path(spec['project']))
    if report['retained_members_sha256'] != spec['members_sha256']:
        raise RuntimeError('Approved cohort changed')
    arrays, motion, statistics = cached_data(spec)
    real_head_checks(root, arrays, motion)
    directory = root / 'warm'
    directory.mkdir(exist_ok=False)
    np.savez_compressed(directory / 'normalization.npz', **statistics)
    loaders = {}
    generator = torch.Generator().manual_seed(42)
    for split in ('train', 'val'):
        take = motion['splits'] == split
        dataset = TensorDataset(*(torch.from_numpy(x[take]) for x in arrays),
                                torch.from_numpy(motion['labels'][take]), torch.from_numpy(motion['gaze'][take]))
        loaders[split] = DataLoader(dataset, batch_size=32, shuffle=split == 'train', num_workers=0,
                                    generator=generator if split == 'train' else None)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    model = CommonStem().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)
    best_key, best = None, None
    for epoch in range(1, 101):
        started = time.monotonic()
        model.train()
        total, count = 0., 0
        for batch in loaders['train']:
            values = [x.cuda() for x in batch]
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model(*values[:4]), values[4], values[5])
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite common warm loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            total += float(loss.detach()) * len(batch[4])
            count += len(batch[4])
        scheduler.step()
        val, labels, prob = evaluate(model, loaders['val'])
        record = {'epoch': epoch, 'train_count': count, 'train_loss': total / count,
                  'validation': val, 'seconds': time.monotonic() - started,
                  'peak_gpu_gib': torch.cuda.max_memory_allocated() / 2**30}
        with (directory / 'history.jsonl').open('a') as out:
            out.write(json.dumps(record) + '\n')
        np.savez_compressed(directory / f'validation_epoch_{epoch:03d}.npz',
                            names=motion['names'][motion['splits'] == 'val'], labels=labels, probabilities=prob)
        key = (val['accuracy'], -val['nll'])
        better = best_key is None or key > best_key
        checkpoint = directory / f'epoch_{epoch:03d}.pt'
        if better or epoch % 5 == 0:
            torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                        'scheduler': scheduler.state_dict(), 'epoch': epoch, 'validation': val,
                        'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state(),
                        'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
                        'loader_rng': generator.get_state()}, checkpoint)
        if better:
            best_key, best = key, {'checkpoint': str(checkpoint), 'epoch': epoch, 'validation': val}
        print(json.dumps(record), flush=True)
    best.update(checkpoint_sha256=digest(best['checkpoint']), normalization_sha256=digest(directory / 'normalization.npz'),
                epochs=100, test_evaluated=False, spec_sha256=digest(root / 'SPEC.json'))
    selected = torch.load(best['checkpoint'], map_location='cpu', weights_only=False)
    model.load_state_dict(selected['model'], strict=True)
    model.eval()
    first = next(iter(loaders['val']))
    x = [v[:2].cuda() for v in first[:4]]
    with torch.no_grad():
        target = model(*x)['logits'].cpu()
        equivalence = {}
        for mode in MODES:
            paired = MotionPair(mode, selected['model']).cuda().eval()
            error = float((paired(*x)['logits'].cpu() - target).abs().max())
            if error != 0:
                raise RuntimeError('Paired heads do not preserve the same actual warm classifier')
            equivalence[mode] = error
            del paired
    write_new(root / 'WARM_SHARED_INITIALIZATION_COMPLETE.json',
              {'real_val': 2, 'test_samples': 0, 'logit_max_abs_error': equivalence})
    write_new(directory / 'TRAINING_COMPLETE.json', best)
    write_new(root / 'WARM_SELECTION_LOCK.json', best)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('prepare', 'warm'), required=True)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    try:
        prepare(args.project, args.root) if args.stage == 'prepare' else warm(args.root)
    except BaseException as error:
        if args.root.exists():
            write_new(args.root / (args.stage.upper() + '_FAILURE.json'),
                      {'type': type(error).__name__, 'message': str(error), 'test_evaluated': False})
        raise
