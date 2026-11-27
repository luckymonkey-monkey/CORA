"""Matched ResNet train/val-only study. Existing test remains closed."""
import argparse
import copy
import csv
import hashlib
import json
import os
import random
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.models import resnet50

from models import SemanticTemporalCORA
from scope import load_protocol, digest
from train_i3d_controls import Videos, seconds, metrics

def write(path, value):
    with Path(path).open('x') as handle:
        json.dump(value, handle, indent=2)

def seed_all():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

class PairedVideos(Videos):
    def __init__(self, records, timing, training):
        assert all(r['split'] in ('train', 'val') for r in records)
        super().__init__(records, timing, 'cabin', training, 'direct_fusion')
        self.epoch = 0

    def __getitem__(self, index):
        row = self.records[index]
        key = f"{row['file_name']}:{self.epoch}:42"
        number = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big')
        state = random.getstate()
        try:
            random.seed(number)
            road, cabin, action, name = super().__getitem__(index)
        finally:
            random.setstate(state)
        flip = self.training and random.Random(number ^ 19).random() < 0.5
        if flip:
            road, cabin = road.flip(-1), cabin.flip(-1)
            action = {2: 4, 4: 2, 3: 5, 5: 3}.get(action, action)
        return road, cabin, action, int(row['gaze_eX']), not flip, name

class Net(nn.Module):
    def __init__(self, weights, mode, frozen):
        super().__init__()
        seed_all()
        base = resnet50(weights=None)
        base.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
        base.fc = nn.Identity()
        self.road = base
        self.cabin = copy.deepcopy(base)
        # Re-seed the common head independently of backbone construction.
        torch.manual_seed(42)
        self.head = SemanticTemporalCORA(2048, 128, alignment=mode == 'cora')
        self.frozen = frozen
        for encoder in (self.road, self.cabin):
            encoder.requires_grad_(not frozen)
        self.register_buffer('mean', torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.road.eval()
            self.cabin.eval()
        return self

    def encode(self, encoder, video):
        b, _, t, h, w = video.shape
        images = video[:, [2, 1, 0]].permute(0, 2, 1, 3, 4).reshape(b*t, 3, h, w)
        images = (images / 255. - self.mean) / self.std
        with torch.set_grad_enabled(self.training and not self.frozen):
            features = torch.cat([encoder(x) for x in images.split(32)])
        return features.float().reshape(b, t, 2048)

    def forward(self, road, cabin):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            r, c = self.encode(self.road, road), self.encode(self.cabin, cabin)
        return self.head(r, c)

def objective(out, action, gaze, valid):
    aux = (F.cross_entropy(out['expected_gaze_logits'], gaze, reduction='none')
           + F.cross_entropy(out['observed_gaze_logits'], gaze, reduction='none'))
    return F.cross_entropy(out['logits'], action) + .2 * (aux * valid).mean()

@torch.no_grad()
def evaluate(model, data, workers):
    model.eval()
    ys, probs, names = [], [], []
    for road, cabin, label, _, _, name in DataLoader(data, batch_size=2, num_workers=workers):
        out = model(road.cuda(), cabin.cuda())
        probs.extend(out['logits'].softmax(-1).cpu().numpy())
        ys.extend(label.tolist())
        names.extend(name)
    assert names == [r['file_name'] for r in data.records]
    return metrics(ys, probs), np.asarray(ys), np.asarray(probs), names

def checkpoint(model, opt, sched, epoch):
    return dict(model=model.state_dict(), optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                epoch=epoch, rng={'python': random.getstate(), 'numpy': np.random.get_state(),
                                 'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all()})

def load_model(args, frozen):
    model = Net(args.weights, args.mode, frozen).cuda()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-5, weight_decay=.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100)
    return model, opt, sched

def smoke(args, records, timing, root):
    data = PairedVideos([r for r in records if r['split'] == 'train'][:4], timing, True)
    val = PairedVideos([r for r in records if r['split'] == 'val'][:5], timing, False)
    model, opt, sched = load_model(args, False)
    names = ['road.conv1.weight', 'road.layer4.2.conv3.weight',
             'cabin.conv1.weight', 'cabin.layer4.2.conv3.weight', 'head.base.1.weight']
    before = {k: model.state_dict()[k].detach().cpu().clone() for k in names}
    bn_before = model.road.bn1.running_mean.detach().clone()
    model.train()
    for batch in DataLoader(data, batch_size=2, shuffle=False):
        road, cabin, y, gaze, valid, _ = batch
        opt.zero_grad(set_to_none=True)
        loss = objective(model(road.cuda(), cabin.cuda()), y.cuda(), gaze.cuda(), valid.cuda())
        loss.backward()
        assert torch.isfinite(loss)
        for key in names:
            grad = dict(model.named_parameters())[key].grad
            assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0, key
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        opt.step()
    assert not torch.equal(bn_before, model.road.bn1.running_mean)
    changed = {k: not torch.equal(v, model.state_dict()[k].cpu()) for k, v in before.items()}
    assert all(changed.values())
    _, labels, probabilities, names_val = evaluate(model, val, 0)
    torch.save(checkpoint(model, opt, sched, 0), root / 'smoke.pt')
    del model, opt, sched
    torch.cuda.empty_cache()
    model, opt, sched = load_model(args, False)
    state = torch.load(root / 'smoke.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(state['model'])
    opt.load_state_dict(state['optimizer'])
    sched.load_state_dict(state['scheduler'])
    _, y2, p2, n2 = evaluate(model, val, 0)
    assert n2 == names_val and np.array_equal(labels, y2)
    error = float(np.abs(p2 - probabilities).max())
    assert error <= 1e-6
    assert len(opt.state) == len(state['optimizer']['state']) > 0
    write(root / 'SMOKE_COMPLETE.json', dict(train=4, validation=5, test=0,
          updated=changed, reload_max_error=error, peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30))

def fit(args, records, timing, root, frozen):
    root.mkdir(exist_ok=False)
    train = PairedVideos([r for r in records if r['split'] == 'train'], timing, True)
    val = PairedVideos([r for r in records if r['split'] == 'val'], timing, False)
    assert len(train) == 994 and len(val) == 285
    model, opt, sched = load_model(args, frozen)
    write(root / 'INITIALIZATION.json', {'mode': args.mode, 'frozen': frozen,
          'trainable': sum(p.numel() for p in model.parameters() if p.requires_grad),
          'weights_sha256': digest(args.weights), 'diagnostic_weights_loaded': False,
          'initial_model_sha256': state_digest(model)})
    best, chosen = (-1., -float('inf')), None
    for epoch in range(1, 101):
        started = time.monotonic()
        train.epoch = epoch
        generator = torch.Generator().manual_seed(42 + epoch)
        loader = DataLoader(train, batch_size=8, shuffle=True, generator=generator,
                            num_workers=2, pin_memory=True)
        model.train()
        total, seen = 0., 0
        for step, (road, cabin, y, gaze, valid, _) in enumerate(loader, 1):
            opt.zero_grad(set_to_none=True)
            out = model(road.cuda(), cabin.cuda())
            loss = objective(out, y.cuda(), gaze.cuda(), valid.cuda())
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step()
            total += float(loss.detach()) * len(y)
            seen += len(y)
            if step == 1 or step % 25 == 0:
                print(json.dumps(dict(mode=args.mode, frozen=frozen, epoch=epoch, step=step,
                      steps=len(loader), train_seen=seen, loss=float(loss.detach()))), flush=True)
        sched.step()
        result, labels, probabilities, names = evaluate(model, val, 2)
        assert seen == 994 and result['count'] == 285
        np.savez_compressed(root / f'validation_epoch_{epoch:03d}.npz',
                            names=names, labels=labels, probabilities=probabilities)
        key = result['accuracy'], -result['nll']
        if key > best or epoch % 5 == 0 or epoch == 100:
            torch.save(checkpoint(model, opt, sched, epoch), root / f'epoch_{epoch:03d}.pt')
        if key > best:
            best, chosen = key, dict(epoch=epoch, validation=result,
                                     checkpoint=f'epoch_{epoch:03d}.pt')
        row = dict(epoch=epoch, train_count=seen, validation=result, train_loss=total/seen,
                   epoch_seconds=time.monotonic()-started,
                   peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30)
        with (root / 'history.jsonl').open('a') as handle:
            handle.write(json.dumps(row)+'\n')
        print(json.dumps(row), flush=True)
    write(root / 'TRAINING_COMPLETE.json', dict(selected=chosen, test_evaluated=False,
          selected_sha256=digest(root / chosen['checkpoint']), epochs=100))

def state_digest(model):
    h = hashlib.sha256()
    for key, value in model.state_dict().items():
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--mode', choices=['direct', 'cora'], required=True)
    parser.add_argument('--phase', choices=['smoke', 'train', 'frozen'], required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    seed_all()
    assert digest(args.weights) == '11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca'
    protocol = args.project / 'outputs/public_bench/daadx_available_protocol_20261029_v1'
    report, records = load_protocol(protocol)
    assert report['counts'] == dict(train=994, val=285, test=148)
    assert report['retained_members_sha256'] == '6042fd6e18d183bcb7497c13c6a4f3b6aa80e9c8f32971265741a337b3b95e00'
    time_csv = Path(report['time_csv'])
    assert digest(time_csv) == report['time_csv_sha256']
    timing = {}
    with time_csv.open() as handle:
        for row in csv.DictReader(handle):
            timing.setdefault(Path(row['name']).stem, (seconds(row['start']), seconds(row['end'])))
    records = [r for r in records if r['split'] in ('train', 'val')]
    root = args.root / args.mode
    root.mkdir(parents=True, exist_ok=True)
    write(root / f'{args.phase.upper()}_STARTED.json', dict(pid=os.getpid(), time=time.time(), test_count=0))
    try:
        if args.phase == 'smoke':
            smoke(args, records, timing, root)
        else:
            assert all((args.root / m / 'SMOKE_COMPLETE.json').exists() for m in ('direct', 'cora'))
            frozen = args.phase == 'frozen'
            fit(args, records, timing, root / ('frozen' if frozen else 'end_to_end'), frozen)
    except BaseException:
        write(root / f'{args.phase.upper()}_FAILURE.json', dict(traceback=traceback.format_exc()))
        raise

if __name__ == '__main__':
    main()
