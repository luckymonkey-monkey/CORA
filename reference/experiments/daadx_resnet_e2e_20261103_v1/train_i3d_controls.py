"""Available-media I3D RGB controls with held-out evaluation and saved states.

Uses the author's I3D endpoints with road/cabin input ablations. The protocol
records missing members and retains the original split assignments.
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss
from torch import nn
from torch.utils.data import DataLoader, Dataset

from models import OfficialI3DControl
from scope import load_protocol, scope_fields


def metrics(labels, probability):
    probability = np.asarray(probability, dtype=np.float64)
    probability = np.clip(probability, 1e-12, 1)
    probability /= probability.sum(1, keepdims=True)
    prediction = probability.argmax(1)
    return {
        'count': len(labels), 'accuracy': float(accuracy_score(labels, prediction)),
        'macro_f1': float(f1_score(labels, prediction, labels=list(range(7)), average='macro', zero_division=0)),
        'weighted_f1': float(f1_score(labels, prediction, labels=list(range(7)), average='weighted', zero_division=0)),
        'nll': float(log_loss(labels, probability, labels=list(range(7)))),
        'confusion_matrix': confusion_matrix(labels, prediction, labels=list(range(7))).tolist(),
    }


def seconds(value):
    parts = [float(part) for part in value.split(':')]
    result = 0.0
    for part in parts:
        result = 60 * result + part
    return result


class Videos(Dataset):
    def __init__(self, records, timing, response, training=False, mode='direct_fusion'):
        self.records = records
        self.timing = timing
        self.response = response
        self.training = training
        self.mode = mode

    def decode(self, path, start, end, rng):
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise RuntimeError(f'Cannot decode required official clip: {path}')
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or count <= 0:
            raise RuntimeError(f'Invalid video header: {path}')
        # Match the released author's observation interval: start-4s to end+1s.
        # This includes the maneuver and is recognition, not pre-onset warning.
        begin = max(0, int((start - 4) * fps))
        finish = min(count, int((end + 1) * fps)) if end is not None else count
        if finish <= begin:
            raise RuntimeError(f'Empty observation interval: {path}')
        edges = np.linspace(begin, finish, 17)
        positions = [min(finish - 1, int(rng.uniform(edges[i], edges[i + 1]))) for i in range(16)]
        frames = []
        for position in positions:
            capture.set(cv2.CAP_PROP_POS_FRAMES, position)
            ok, frame = capture.read()
            if not ok:
                capture.release()
                raise RuntimeError(f'Failed required frame {position}: {path}')
            frames.append(cv2.resize(frame, (224, 224), interpolation=cv2.INTER_LINEAR))
        capture.release()
        # The released loader returns OpenCV BGR values in [0,255]. Keep this
        # convention explicit; changing it is a separately named experiment.
        return torch.from_numpy(np.stack(frames).transpose(3, 0, 1, 2).copy()).float()

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        key = Path(record['file_name']).stem
        start, end = self.timing.get(key, (0, None))
        seed = (random.randrange(2**32) if self.training else
                int.from_bytes(hashlib.sha256((record['file_name'] + ':42').encode()).digest()[:4], 'big'))
        road = (self.decode(record['paths']['road'], start, end, random.Random(seed))
                if self.mode != 'cabin_only' else None)
        response = (self.decode(record['paths'][self.response], start, end, random.Random(seed))
                    if self.mode != 'road_only' else None)
        if road is None:
            road = torch.zeros_like(response)
        if response is None:
            response = torch.zeros_like(road)
        return road, response, int(record['maneuver']), record['file_name']


def resolve_training_recipe(name, lr=None, weight_decay=None, flip_probability=None):
    recipes = {
        'paper_adamw': {'optimizer_name': 'adamw', 'lr': 5e-5,
                        'weight_decay': 0.05, 'flip_probability': 0.5},
        'released_sgd': {'optimizer_name': 'sgd', 'lr': 0.008,
                         'weight_decay': 0.001, 'flip_probability': 0.0},
    }
    if name not in recipes:
        raise ValueError('Unknown I3D training recipe')
    settings = dict(recipes[name])
    for key, value in (('lr', lr), ('weight_decay', weight_decay), ('flip_probability', flip_probability)):
        if value is not None:
            settings[key] = value
    if (not all(math.isfinite(settings[key]) for key in ('lr', 'weight_decay', 'flip_probability'))
            or settings['lr'] <= 0 or settings['weight_decay'] < 0
            or not 0 <= settings['flip_probability'] <= 1):
        raise ValueError('Invalid I3D learning rate, weight decay or flip probability')
    return settings


class I3DTrainingVideos(Videos):
    """Image-space augmentation for I3D only; cached-feature decoding stays unchanged."""

    def __init__(self, *args, flip_probability=0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.flip_probability = flip_probability

    def __getitem__(self, index):
        road, response, target, name = super().__getitem__(index)
        if self.training and self.flip_probability and random.random() < self.flip_probability:
            target = {2: 4, 4: 2, 3: 5, 5: 3}.get(target, target)
            road, response = road.flip(-1), response.flip(-1)
        return road, response, target, name


def prepare_i3d_input(video, convention):
    if convention == 'author_bgr255':
        return video
    if convention == 'kinetics_rgb_unit':
        return video.flip(1).div(127.5).sub(1)
    raise ValueError(convention)


@torch.no_grad()
def evaluate(model, loader, device, convention='author_bgr255'):
    model.eval()
    labels, probability, names = [], [], []
    for road, response, target, ids in loader:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            logits = model(prepare_i3d_input(road.to(device), convention),
                           prepare_i3d_input(response.to(device), convention))
        labels.extend(target.tolist())
        probability.extend(logits.float().softmax(-1).cpu().numpy())
        names.extend(ids)
    return metrics(labels, probability), np.array(labels), np.array(probability), names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol-dir', type=Path, required=True)
    parser.add_argument('--time-csv', type=Path, required=True)
    parser.add_argument('--i3d-source', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--mode', choices=['road_only', 'cabin_only', 'direct_fusion'], required=True)
    parser.add_argument('--response-view', choices=['cabin', 'gaze'], default='cabin')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--accumulation', type=int, default=1)
    parser.add_argument('--input-normalization', choices=['author_bgr255', 'kinetics_rgb_unit'],
                        default='author_bgr255')
    parser.add_argument('--training-recipe', choices=['paper_adamw', 'released_sgd'],
                        default='paper_adamw')
    parser.add_argument('--lr', type=float)
    parser.add_argument('--weight-decay', type=float)
    parser.add_argument('--flip-probability', type=float)
    parser.add_argument('--dropout', type=float, default=0.45)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--smoke-clips', type=int, default=2)
    args = parser.parse_args()
    overrides = {key: getattr(args, key) for key in ('lr', 'weight_decay', 'flip_probability')
                 if getattr(args, key) is not None}
    settings = resolve_training_recipe(args.training_recipe, args.lr, args.weight_decay, args.flip_probability)
    args.lr, args.weight_decay = settings['lr'], settings['weight_decay']
    args.flip_probability = settings['flip_probability']
    settings.update({'dropout': args.dropout, 'schedule': 'released_I3D_cosine_T_epochs'})
    if min(args.epochs, args.batch_size, args.accumulation) < 1 or args.workers < 0:
        raise ValueError('Epochs/batch/accumulation must be positive and workers nonnegative')
    if not 0 <= args.dropout < 1:
        raise ValueError('Dropout must be in [0,1)')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    report, records = load_protocol(args.protocol_dir)
    if args.response_view != 'cabin':
        raise RuntimeError('The frozen available-media supplement is road+cabin only')
    if args.smoke:
        records = [row for row in records if row['paths']['road'] and row['paths'][args.response_view]][:args.smoke_clips]
        if len(records) < args.smoke_clips:
            raise RuntimeError('Not enough real clips for the requested software capacity test')
    timing = {}
    with args.time_csv.open() as handle:
        for row in csv.DictReader(handle):
            key = Path(row['name']).stem
            timing.setdefault(key, (seconds(row['start']), seconds(row['end'])))
    spec = importlib.util.spec_from_file_location('official_i3d_single', args.i3d_source)
    source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source)
    state = torch.load(args.weights, map_location='cpu', weights_only=True)
    model = OfficialI3DControl(source.InceptionI3d, args.mode, state, dropout=args.dropout)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    if settings['optimizer_name'] == 'adamw':
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    config = {**vars(args), **scope_fields(report), 'csv_sha256': report['csv_sha256'],
              'source_sha256': {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                for name in ('train_i3d_controls.py', 'models.py')},
              'official_i3d_source_sha256': hashlib.sha256(args.i3d_source.read_bytes()).hexdigest(),
              'pretrained_sha256': hashlib.sha256(args.weights.read_bytes()).hexdigest(),
              'normalization': args.input_normalization, 'observation': '[max(0,start-4s),end+1s]',
              'training_settings': settings, 'training_overrides': overrides,
              'training_reference': 'ICCV 2025 supplement section 4; released I3D cosine schedule',
              'flip_scope': 'I3D maneuver labels only, author mapping 2<->4 and 3<->5; no gaze-label augmentation',
              'drop_last_evaluation': False, 'selection': 'validation accuracy then lower NLL',
              'smoke_only': args.smoke}
    (args.output_dir / 'config.json').write_text(json.dumps(config, indent=2, default=str))
    datasets = {split: I3DTrainingVideos([row for row in records if row['split'] == split], timing,
                              args.response_view, training=split == 'train', mode=args.mode,
                              flip_probability=args.flip_probability)
                for split in ('train', 'val', 'test')}
    loaders = {split: DataLoader(dataset, batch_size=args.batch_size, shuffle=split == 'train',
                                 num_workers=args.workers, drop_last=False) for split, dataset in datasets.items()}
    if args.smoke:
        loaders['train'] = DataLoader(I3DTrainingVideos(records, timing, args.response_view, mode=args.mode,
                                                      training=True, flip_probability=args.flip_probability),
                                      batch_size=args.batch_size, num_workers=args.workers)
    best, best_path = (-1.0, float('-inf')), None
    for epoch in range(1, (1 if args.smoke else args.epochs) + 1):
        model.train()
        epoch_lr = optimizer.param_groups[0]['lr']
        started, total_loss = time.monotonic(), 0.0
        optimizer.zero_grad(set_to_none=True)
        batches = len(loaders['train'])
        for step, (road, response, target, _) in enumerate(loaders['train'], 1):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                logits = model(prepare_i3d_input(road.to(device), args.input_normalization),
                               prepare_i3d_input(response.to(device), args.input_normalization))
                raw_loss = nn.functional.cross_entropy(logits.float(), target.to(device))
                group_size = min(args.accumulation, batches - ((step - 1) // args.accumulation) * args.accumulation)
                loss = raw_loss / group_size
            if not torch.isfinite(loss):
                raise RuntimeError('non-finite training loss')
            loss.backward()
            if step % args.accumulation == 0 or step == batches:
                nn.utils.clip_grad_norm_(model.parameters(), 5)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            total_loss += float(raw_loss.detach())
            if step == 1 or step % 50 == 0:
                print(json.dumps({'epoch': epoch, 'batch': step, 'batches': batches,
                                  'loss': float(raw_loss.detach()),
                                  'peak_gpu_gib': torch.cuda.max_memory_allocated() / 2**30 if device.type == 'cuda' else 0}), flush=True)
        scheduler.step()
        checkpoint = args.output_dir / f'epoch_{epoch:03d}.pt'
        if args.smoke:
            torch.save({'model': model.state_dict(), 'epoch': epoch}, checkpoint)
            torch.load(checkpoint, map_location='cpu', weights_only=True)
            (args.output_dir / 'SMOKE_COMPLETE.json').write_text(json.dumps({
                'save_reload': True, 'loss': total_loss / batches,
                'batch_size': args.batch_size, 'clips': len(records),
                'seconds': time.monotonic() - started,
                'peak_gpu_gib': torch.cuda.max_memory_allocated() / 2**30 if device.type == 'cuda' else 0}))
            return
        val_metrics, y, probability, names = evaluate(model, loaders['val'], device, args.input_normalization)
        record = {'epoch': epoch, 'train_loss': total_loss / batches, 'seconds': time.monotonic() - started,
                  'epoch_lr': epoch_lr, 'next_epoch_lr': optimizer.param_groups[0]['lr'],
                  'validation': val_metrics}
        with (args.output_dir / 'history.jsonl').open('a') as handle:
            handle.write(json.dumps(record) + '\n')
        np.savez_compressed(args.output_dir / f'validation_epoch_{epoch:03d}.npz',
                            labels=y, probabilities=probability, names=names)
        key = (val_metrics['accuracy'], -val_metrics['nll'])
        if key > best or epoch % 5 == 0:
            torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                        'scheduler': scheduler.state_dict(),
                        'epoch': epoch, 'validation': val_metrics}, checkpoint)
        if key > best:
            best, best_path = key, checkpoint
        print(json.dumps(record), flush=True)
    selected = torch.load(best_path, map_location='cpu', weights_only=False)
    model.load_state_dict(selected['model'])
    result, y, probability, names = evaluate(model, loaders['test'], device, args.input_normalization)
    np.savez_compressed(args.output_dir / 'test_predictions.npz', labels=y, probabilities=probability, names=names)
    (args.output_dir / 'results.json').write_text(json.dumps({
        'selected_checkpoint': str(best_path), 'validation': selected['validation'], 'test': result,
        **scope_fields(report), 'official_split_complete': False, 'csv_sha256': report['csv_sha256']}, indent=2))


if __name__ == '__main__':
    main()
