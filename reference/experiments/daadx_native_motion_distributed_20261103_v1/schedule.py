"""Deterministic real-member accounting, including masked distributed padding."""

import hashlib
import math
import random


def frame_positions(name, start, end, fps, count, epoch=None):
    if not math.isfinite(fps) or fps <= 0 or count <= 0:
        raise ValueError('Invalid video header')
    begin = max(0, int((start - 4) * fps))
    finish = min(count, int((end + 1) * fps)) if end is not None else count
    if finish <= begin:
        raise ValueError('Empty author observation window')
    key = name + ':42' if epoch is None else name + ':42:train_epoch:' + str(epoch)
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], 'big')
    rng = random.Random(seed)
    # Match numpy.linspace's endpoint and arithmetic for the fixed validation sample.
    step = (finish - begin) / 16
    edges = [begin + i * step for i in range(16)] + [finish]
    return [min(finish - 1, int(rng.uniform(edges[i], edges[i + 1]))) for i in range(16)]


def epoch_groups(count, epoch, batch=16, world=4):
    if count <= 0 or batch % world or batch <= 0:
        raise ValueError('Require positive data and an integral accumulation group')
    order = list(range(count))
    random.Random(42 + epoch).shuffle(order)
    result = []
    for offset in range(0, count, batch):
        real = order[offset:offset + batch]
        padded = real + [None] * (batch - len(real))
        result.append({'real': len(real), 'ranks': [padded[rank::world] for rank in range(world)]})
    return result


def ordered_predictions(shards, names):
    rows = [row for shard in shards for row in shard]
    found = [row['name'] for row in rows]
    if len(names) != len(set(names)) or len(found) != len(set(found)) or set(found) != set(names):
        raise RuntimeError('Validation must contain each approved member exactly once')
    by_name = {row['name']: row for row in rows}
    return [by_name[name] for name in names]


def warm_cosine(update, total):
    warmup = max(1, math.ceil(total * 0.05))
    if update < warmup:
        return (update + 1) / warmup
    progress = (update - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(progress, 1)))
