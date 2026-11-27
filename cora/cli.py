"""Train on feature tensors or infer from a trusted head checkpoint."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, log_loss

from . import SemanticTemporalCORA, NativeFusion


def load_data(path, supervised=False):
    with np.load(path, allow_pickle=False) as f:
        data = {k: f[k].copy() for k in f.files}
    for key in ('road', 'cabin'):
        x = data[key]
        if x.ndim != 3 or not np.isfinite(x).all():
            raise ValueError(f'{key}: expected finite [N,T,D] features')
    if data['road'].shape != data['cabin'].shape or not len(data['road']):
        raise ValueError('Paired features must have equal nonempty shapes')
    n = len(data['road'])
    if 'ids' not in data or data['ids'].dtype.kind not in 'US':
        raise ValueError('Provide string ids for split-overlap checks')
    if data['ids'].shape != (n,) or len(set(data['ids'].tolist())) != n:
        raise ValueError('ids must be unique within each split')
    for key, limit in [('labels', 7), ('gaze', 15)]:
        if supervised or key in data:
            y = data[key]
            if y.shape != (n,) or y.dtype.kind not in 'iu' or np.any((y < 0) | (y >= limit)):
                raise ValueError(f'{key}: expected {n} integer class indices in [0,{limit})')
    return data


def build(config):
    if config['family'] == 'temporal':
        return SemanticTemporalCORA(config['dim'], hidden=config['hidden'], alignment=config['alignment'])
    return NativeFusion('native_cora' if config['alignment'] else 'query_fusion',
                        dim=config['dim'], hidden=config['hidden'])


def loss(out, labels, gaze):
    expected = out.get('expected_gaze_logits', out.get('expected'))
    observed = out.get('observed_gaze_logits', out.get('observed'))
    return F.cross_entropy(out['logits'], labels) + .2 * (
        F.cross_entropy(expected, gaze) + F.cross_entropy(observed, gaze))


@torch.no_grad()
def predict(model, data, device, batch_size):
    model.eval()
    result = []
    for start in range(0, len(data['road']), batch_size):
        views = [torch.as_tensor(data[k][start:start+batch_size], dtype=torch.float32, device=device)
                 for k in ('road', 'cabin')]
        result.append(model(*views)['logits'].softmax(-1).cpu().numpy())
    return np.concatenate(result)


def metrics(labels, probs):
    p, r, f, _ = precision_recall_fscore_support(labels, probs.argmax(-1), labels=list(range(7)),
                                               average='macro', zero_division=0)
    return dict(accuracy=float(accuracy_score(labels, probs.argmax(-1))), macro_precision=float(p),
                macro_recall=float(r), macro_f1=float(f), nll=float(log_loss(labels, probs, labels=list(range(7)))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    train = sub.add_parser('train')
    train.add_argument('--train', required=True)
    train.add_argument('--val', required=True)
    train.add_argument('--family', choices=['temporal', 'native'], default='temporal')
    train.add_argument('--direct-fusion', action='store_true')
    train.add_argument('--hidden', type=int, default=128)
    train.add_argument('--epochs', type=int, default=100)
    train.add_argument('--lr', type=float, default=5e-5)
    infer = sub.add_parser('infer')
    infer.add_argument('--checkpoint', required=True)
    infer.add_argument('--data', required=True)
    for p in (train, infer):
        p.add_argument('--output', required=True)
        p.add_argument('--batch-size', type=int, default=32)
        p.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('batch-size must be positive')
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(4)
    if args.command == 'infer':
        state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        model = build(state['config']).to(args.device)
        model.load_state_dict(state['model'])
        data = load_data(args.data)
        probs = predict(model, data, args.device, args.batch_size)
        with Path(args.output).open('xb') as f:
            np.savez_compressed(f, ids=data['ids'], probabilities=probs, predictions=probs.argmax(-1))
        if 'labels' in data:
            print(json.dumps(metrics(data['labels'], probs)))
        return
    if args.epochs < 1:
        parser.error('epochs must be positive')
    tr, val = load_data(args.train, True), load_data(args.val, True)
    if set(tr['ids'].tolist()) & set(val['ids'].tolist()):
        raise ValueError('Train/validation identities overlap')
    if tr['road'].shape[1:] != val['road'].shape[1:]:
        raise ValueError('Train/validation feature dimensions differ')
    config = dict(family=args.family, dim=tr['road'].shape[-1], hidden=args.hidden,
                  alignment=not args.direct_fusion)
    model = build(config).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    (root/'config.json').write_text(json.dumps(vars(args) | {'model': config}, indent=2))
    best = (-1., -float('inf'))
    for epoch in range(1, args.epochs+1):
        model.train()
        indices = torch.randperm(len(tr['road'])).numpy()
        for batch in range(0, len(indices), args.batch_size):
            ix = indices[batch:batch+args.batch_size]
            tensors = [torch.as_tensor(tr[k][ix], device=args.device,
                       dtype=torch.float32 if k in ('road', 'cabin') else torch.long)
                       for k in ('road', 'cabin', 'labels', 'gaze')]
            optimizer.zero_grad(set_to_none=True)
            objective = loss(model(*tensors[:2]), *tensors[2:])
            if not torch.isfinite(objective):
                raise RuntimeError('Non-finite training loss')
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
        scheduler.step()
        probs = predict(model, val, args.device, args.batch_size)
        score = metrics(val['labels'], probs)
        np.savez_compressed(root/f'val_{epoch:03d}.npz', ids=val['ids'], probabilities=probs, labels=val['labels'])
        with (root/'history.jsonl').open('a') as f:
            f.write(json.dumps({'epoch': epoch, **score})+'\n')
        key = (score['accuracy'], -score['nll'])
        state = {'config': config, 'model': model.state_dict(), 'epoch': epoch}
        if key > best:
            best = key
            torch.save(state, root/'best.pt')
        if epoch % 5 == 0 or epoch == args.epochs:
            torch.save(state, root/f'epoch_{epoch:03d}.pt')
        print(json.dumps({'epoch': epoch, **score}), flush=True)


if __name__ == '__main__':
    main()
