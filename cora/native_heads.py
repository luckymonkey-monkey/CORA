"""Task-query readout of frozen native-video tokens with isolated response references."""

import torch
from torch import nn
from torch.nn import functional as F


class ReadoutView(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.readout = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU())

    def forward(self, values):
        if values.shape[1] != 41:
            raise ValueError('Expected 8x5 video-region tokens followed by one assistant readout')
        return self.readout(values[:, -1]), None


class QueryView(ReadoutView):
    def __init__(self, dim, hidden):
        super().__init__(dim, hidden)
        self.token = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU())
        self.time = nn.Parameter(torch.empty(1, 8, 1, hidden))
        self.space = nn.Parameter(torch.empty(1, 1, 5, hidden))
        nn.init.normal_(self.time, std=0.02)
        nn.init.normal_(self.space, std=0.02)
        self.pool = nn.MultiheadAttention(hidden, 4, dropout=0.1, batch_first=True)
        self.mix = nn.Sequential(nn.LayerNorm(2 * hidden), nn.Linear(2 * hidden, hidden),
                                 nn.GELU(), nn.Dropout(0.3))

    def forward(self, values):
        query, _ = super().forward(values)
        tokens = self.token(values[:, :40]).reshape(len(values), 8, 5, -1)
        tokens = (tokens + self.time + self.space).flatten(1, 2)
        context, _ = self.pool(query[:, None], tokens, tokens, need_weights=False)
        return self.mix(torch.cat((query, context[:, 0]), -1)), tokens


class NativeFusion(nn.Module):
    def __init__(self, mode='query_fusion', dim=5120, hidden=128, width=None):
        super().__init__()
        if mode not in ('terminal_fusion', 'query_fusion', 'native_cora', 'native_cross_cora'):
            raise ValueError('Unknown sealed native-video head family')
        self.mode = mode
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            view = ReadoutView if mode == 'terminal_fusion' else QueryView
            self.road, self.cabin = view(dim, hidden), view(dim, hidden)
            self.expected, self.observed = nn.Linear(hidden, 15), nn.Linear(hidden, 15)
            self.classifier = nn.Sequential(nn.LayerNorm(2 * hidden),
                  nn.Linear(2 * hidden, hidden if width is None else width), nn.GELU(), nn.Dropout(0.3),
                  nn.Linear(hidden if width is None else width, 7))
        if mode in ('native_cora', 'native_cross_cora'):
            self.relation = nn.Sequential(nn.LayerNorm(47), nn.Linear(47, hidden),
                                          nn.GELU(), nn.Dropout(0.3))
            self.gate = nn.Sequential(nn.Linear(hidden, hidden), nn.Sigmoid())
            self.correction = nn.Linear(hidden, 7)
            nn.init.zeros_(self.correction.weight)
            nn.init.zeros_(self.correction.bias)
        if mode == 'native_cross_cora':
            self.road_cross = nn.MultiheadAttention(hidden, 4, dropout=0.1, batch_first=True)
            self.cabin_cross = nn.MultiheadAttention(hidden, 4, dropout=0.1, batch_first=True)
            self.road_norm, self.cabin_norm = nn.LayerNorm(hidden), nn.LayerNorm(hidden)

    def forward(self, road, cabin):
        r, rt = self.road(road)
        c, ct = self.cabin(cabin)
        # Both response summaries precede any use of the opposite camera.
        expected, observed = self.expected(r), self.observed(c)
        reference = r
        if self.mode == 'native_cross_cora':
            dr, _ = self.road_cross(r[:, None], ct, ct, need_weights=False)
            dc, _ = self.cabin_cross(c[:, None], rt, rt, need_weights=False)
            r, c = self.road_norm(r + dr[:, 0]), self.cabin_norm(c + dc[:, 0])
        logits = self.classifier(torch.cat((r, c), dim=-1))
        if self.mode in ('native_cora', 'native_cross_cora'):
            p = expected.softmax(-1).clamp_min(1e-6).detach()
            q = observed.softmax(-1).clamp_min(1e-6).detach()
            log_ratio = q.log() - p.log()
            relation = torch.cat((q - p, (q - p).abs(), log_ratio,
                                  (q * log_ratio).sum(-1, keepdim=True), (p * q).sum(-1, keepdim=True)), -1)
            logits = logits + self.correction(self.gate(reference) * self.relation(relation))
        return {'logits': logits, 'expected': expected, 'observed': observed}


def count(model):
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def matching_width(dim=5120, hidden=128):
    base = count(NativeFusion('query_fusion', dim, hidden))
    target = count(NativeFusion('native_cross_cora', dim, hidden))
    return hidden + round((target - base) / (2 * hidden + 8)), target


def objective(output, labels, gaze, weight):
    return (F.cross_entropy(output['logits'], labels, weight=weight, label_smoothing=0.05)
            + 0.2 * F.cross_entropy(output['expected'], gaze)
            + 0.2 * F.cross_entropy(output['observed'], gaze))
