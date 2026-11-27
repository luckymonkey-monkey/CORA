"""Native time/region motion-semantic stem and capacity-matched adapter heads."""

import torch
from torch import nn
from torch.nn import functional as F

MODES = ('motion_direct', 'motion_cross')


class NativeView(nn.Module):
    def __init__(self, hidden=256, dim=5120):
        super().__init__()
        self.project = nn.Linear(dim, hidden)
        self.time = nn.Parameter(torch.randn(1, 8, 1, hidden) * 0.02)
        self.space = nn.Parameter(torch.randn(1, 1, 5, hidden) * 0.02)

    def forward(self, value):
        if value.ndim != 3 or value.shape[1] != 41:
            raise ValueError('Require eight times/five regions plus terminal token')
        projected = self.project(value)
        grid = F.gelu(projected[:, :40].reshape(len(value), 8, 5, -1) + self.time + self.space)
        terminal = F.gelu(projected[:, 40:])
        sequence = torch.cat((grid.flatten(1, 2), terminal), dim=1)
        pooled = 0.5 * (sequence[:, :40].mean(1) + sequence[:, 40])
        return sequence, pooled


class CommonStem(nn.Module):
    def __init__(self, hidden=256, dim=5120):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            self.motion4 = nn.Linear(832, hidden)
            self.motion5 = nn.Linear(1024, hidden)
            self.motion_time = nn.Parameter(torch.randn(1, 6, hidden) * 0.02)
            self.road, self.cabin = NativeView(hidden, dim), NativeView(hidden, dim)
            self.expected, self.observed = nn.Linear(2 * hidden, 15), nn.Linear(hidden, 15)
            self.classifier = nn.Sequential(nn.LayerNorm(3 * hidden), nn.Linear(3 * hidden, hidden),
                                            nn.GELU(), nn.Dropout(0.3), nn.Linear(hidden, 7))
            nn.init.zeros_(self.classifier[-1].weight)
            nn.init.zeros_(self.classifier[-1].bias)

    def encode(self, motion4, motion5, road, cabin):
        motion = torch.cat((self.motion4(motion4), self.motion5(motion5)), 1)
        if motion.shape[1] != 6:
            raise ValueError('Require four coarse and two terminal motion states')
        motion = F.gelu(motion + self.motion_time)
        r, rp = self.road(road)
        c, cp = self.cabin(cabin)
        mp = motion.mean(1)
        expected = self.expected(torch.cat((mp, rp), -1))
        observed = self.observed(cp)
        return motion, r, c, mp, rp, cp, expected, observed

    def forward(self, motion4, motion5, road, cabin):
        _, _, _, mp, rp, cp, expected, observed = self.encode(motion4, motion5, road, cabin)
        return {'logits': self.classifier(torch.cat((mp, rp, cp), -1)),
                'expected': expected, 'observed': observed}


class MotionPair(nn.Module):
    def __init__(self, mode, common_state=None, hidden=256, dim=5120):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.stem = CommonStem(hidden, dim)
        if common_state is not None:
            self.stem.load_state_dict(common_state, strict=True)
        if mode == 'motion_direct':
            self.residual = nn.Sequential(nn.Linear(3 * hidden, 321), nn.GELU(), nn.Dropout(0.3),
                                          nn.Linear(321, hidden))
            nn.init.zeros_(self.residual[-1].weight)
            nn.init.zeros_(self.residual[-1].bias)
        else:
            self.attention = nn.MultiheadAttention(hidden, 4, dropout=0.1, batch_first=True)
            self.delta_norm = nn.LayerNorm(hidden)
            self.residual = nn.Linear(hidden, hidden)
            nn.init.zeros_(self.residual.weight)
            nn.init.zeros_(self.residual.bias)

    def forward(self, motion4, motion5, road, cabin):
        motion, r, c, mp, rp, cp, expected, observed = self.stem.encode(motion4, motion5, road, cabin)
        if self.mode == 'motion_direct':
            delta = self.residual(torch.cat((mp, rp, cp), -1))
        else:
            tokens = torch.cat((r, c), 1)
            attended, _ = self.attention(motion, tokens, tokens, need_weights=False)
            delta = self.residual(self.delta_norm(attended.mean(1)))
        return {'logits': self.stem.classifier(torch.cat((mp + delta, rp, cp), -1)),
                'expected': expected, 'observed': observed}


def objective(output, target, gaze, weight=None):
    return (F.cross_entropy(output['logits'], target, weight=weight,
                            label_smoothing=0.05 if weight is not None else 0., reduction='none').mean()
            + 0.2 * F.cross_entropy(output['expected'], gaze)
            + 0.2 * F.cross_entropy(output['observed'], gaze))


def counts():
    values = {name: sum(p.numel() for p in MotionPair(name).parameters()) for name in MODES}
    if abs(values[MODES[0]] - values[MODES[1]]) / max(values.values()) >= 0.01:
        raise ValueError('Head capacities do not match')
    return values
