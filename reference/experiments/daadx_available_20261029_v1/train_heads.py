"""Available-media supplementary fusion and temporal CORA, original assignments."""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from models import SemanticTemporalCORA, semantic_loss
from train_i3d_controls import metrics
from scope import load_protocol, scope_fields, validate_cache


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ys, probabilities = [], []
    for road, cabin, label, _ in loader:
        output = model(road.to(device), cabin.to(device))
        probabilities.extend(output['logits'].softmax(-1).cpu().numpy())
        ys.extend(label.tolist())
    return metrics(ys, probabilities), np.asarray(ys), np.asarray(probabilities)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--protocol-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--model', choices=['fusion', 'fusion_aux', 'semantic_cora'], required=True)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    metadata = json.loads((args.cache_dir / 'manifest.json').read_text())
    if not metadata.get('cache_complete'):
        raise RuntimeError('Incomplete feature cache')
    if metadata.get('diagnostic_only', False) != args.smoke:
        raise RuntimeError('Diagnostic caches require --smoke and cannot be used for formal results')
    cache = np.load(args.cache_dir / 'features.npz', allow_pickle=False)
    report, records = load_protocol(args.protocol_dir)
    validate_cache(cache, metadata, report, records)
    if len(cache['labels']) != sum(metadata['counts'].values()):
        raise RuntimeError('Cache row count differs from official CSV rows')
    loaders = {}
    for split in ('train', 'val', 'test'):
        mask = cache['splits'] == split
        if int(mask.sum()) != metadata['counts'][split]:
            raise RuntimeError('Official split membership count changed')
        values = torch.from_numpy(cache['features'][mask].astype(np.float32))
        dataset = TensorDataset(values[:, :, 0], values[:, :, 1],
                                torch.tensor(cache['labels'][mask]), torch.tensor(cache['gaze'][mask]))
        loaders[split] = DataLoader(dataset, batch_size=32, shuffle=split == 'train', num_workers=0)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SemanticTemporalCORA(cache['features'].shape[-1], args.hidden,
                                 alignment=args.model == 'semantic_cora').to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / 'config.json').write_text(json.dumps({
        **vars(args), **scope_fields(report), 'cache': metadata, 'parameters': sum(p.numel() for p in model.parameters()),
        'source_sha256': {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                          for name in ('train_heads.py', 'models.py', 'train_i3d_controls.py')},
        'alignment_scope': 'Final clip-level gaze distributions; no annotation is an inference input',
        'selection': 'validation accuracy then lower NLL'}, default=str, indent=2))
    best, best_path = (-1.0, float('-inf')), None
    for epoch in range(1, args.epochs + 1):
        started = time.monotonic()
        model.train()
        losses = []
        for road, cabin, label, gaze in loaders['train']:
            output = model(road.to(device), cabin.to(device))
            loss = (F.cross_entropy(output['logits'], label.to(device)) if args.model == 'fusion'
                    else semantic_loss(output, label.to(device), gaze.to(device)))
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()
        val, ys, probabilities = evaluate(model, loaders['val'], device)
        record = {'epoch': epoch, 'train_loss': float(np.mean(losses)), 'validation': val,
                  'seconds': time.monotonic() - started,
                  'peak_gpu_gib': torch.cuda.max_memory_allocated() / 2**30 if device.type == 'cuda' else 0}
        with (args.output_dir / 'history.jsonl').open('a') as handle:
            handle.write(json.dumps(record) + '\n')
        np.savez_compressed(args.output_dir / f'validation_epoch_{epoch:03d}.npz',
                            labels=ys, probabilities=probabilities,
                            names=cache['names'][cache['splits'] == 'val'])
        key = (val['accuracy'], -val['nll'])
        path = args.output_dir / f'epoch_{epoch:03d}.pt'
        if key > best or epoch % 5 == 0:
            torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                        'scheduler': scheduler.state_dict(), 'epoch': epoch, 'validation': val}, path)
        if key > best:
            best, best_path = key, path
        print(json.dumps(record), flush=True)
    state = torch.load(best_path, map_location='cpu', weights_only=False)
    model.load_state_dict(state['model'])
    result, ys, probability = evaluate(model, loaders['test'], device)
    np.savez_compressed(args.output_dir / 'test_predictions.npz', labels=ys, probabilities=probability,
                        names=cache['names'][cache['splits'] == 'test'])
    (args.output_dir / ('SMOKE_COMPLETE.json' if args.smoke else 'results.json')).write_text(json.dumps({
        'selected_checkpoint': str(best_path), 'validation': state['validation'], 'test': result,
        'model': args.model, 'family': metadata['family'], 'diagnostic_only': args.smoke,
        **scope_fields(report), 'csv_sha256': metadata['csv_sha256']}, indent=2))


if __name__ == '__main__':
    main()
