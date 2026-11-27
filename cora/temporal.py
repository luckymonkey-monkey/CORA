"""Small trainable temporal controls and semantic CORA for DAAD-X."""

import torch
from torch import nn
from torch.nn import functional as F


class TemporalEncoder(nn.Module):
    def __init__(self, input_dim, hidden=128, dropout=0.3):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden), nn.GELU())
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, sequence):
        output, _ = self.gru(self.project(sequence))
        return self.drop(output)


class SemanticTemporalCORA(nn.Module):
    """Road predicts gaze expectation; cabin predicts the observed gaze.

    The maneuver head keeps a direct visual path and learns a gated semantic
    correction from semantic relation features. The two gaze heads share the
    clip-level annotation during training; inference consumes visual features.
    """

    def __init__(self, input_dim, hidden=128, classes=7, gaze_classes=15,
                 dropout=0.3, alignment=True):
        super().__init__()
        self.use_alignment = alignment
        self.road = TemporalEncoder(input_dim, hidden, dropout)
        self.cabin = TemporalEncoder(input_dim, hidden, dropout)
        self.expected_gaze = nn.Linear(hidden, gaze_classes)
        self.observed_gaze = nn.Linear(hidden, gaze_classes)
        self.base = nn.Sequential(nn.LayerNorm(2 * hidden), nn.Linear(2 * hidden, classes))
        self.compatibility = nn.Sequential(
            nn.Linear(3 * gaze_classes + 2, hidden), nn.GELU(), nn.Dropout(dropout))
        self.gate = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.Sigmoid())
        self.correction = nn.Linear(hidden, classes)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)

    def forward(self, road, cabin, intervention='none'):
        road_sequence = self.road(road)
        cabin_sequence = self.cabin(cabin)
        expected_logits = self.expected_gaze(road_sequence)
        observed_logits = self.observed_gaze(cabin_sequence)
        p = expected_logits.softmax(-1).clamp_min(1e-6)
        q = observed_logits.softmax(-1).clamp_min(1e-6)
        if intervention == 'shuffle':
            if road.shape[0] < 2:
                raise ValueError('shuffle requires at least two observations')
            q = q.roll(1, dims=0)
        elif intervention not in ('none', 'zero'):
            raise ValueError(intervention)
        # Detach probability targets so the maneuver loss cannot redefine
        # which gaze distributions count as expected or observed.
        p, q = p.detach(), q.detach()
        log_ratio = q.log() - p.log()
        kl = (q * log_ratio).sum(-1, keepdim=True)
        overlap = (p * q).sum(-1, keepdim=True)
        relation = torch.cat((q - p, (q - p).abs(), log_ratio, kl, overlap), -1)
        visual = torch.cat((road_sequence[:, -1], cabin_sequence[:, -1]), -1)
        # The gaze explanation supervises the complete clip, not every prefix.
        # Compare the two supervised final-history distributions at the head.
        correction = self.correction(self.gate(visual) * self.compatibility(relation[:, -1]))
        if not self.use_alignment or intervention == 'zero':
            correction = correction * 0
        return {
            'logits': self.base(visual) + correction,
            'expected_gaze_logits': expected_logits[:, -1],
            'observed_gaze_logits': observed_logits[:, -1],
            'compatibility_kl': kl.squeeze(-1),
            'correction_logits': correction,
        }


def semantic_loss(output, action, gaze, auxiliary_weight=0.2):
    action_loss = F.cross_entropy(output['logits'], action)
    reference_loss = F.cross_entropy(output['expected_gaze_logits'], gaze)
    observation_loss = F.cross_entropy(output['observed_gaze_logits'], gaze)
    return action_loss + auxiliary_weight * (reference_loss + observation_loss)


class OfficialI3DControl(nn.Module):
    """Adapt the author's single-view I3D endpoints to declared RGB views."""

    def __init__(self, backbone_class, mode, pretrained_state, dropout=0.45):
        super().__init__()
        if mode not in ('road_only', 'cabin_only', 'direct_fusion'):
            raise ValueError(mode)
        self.mode = mode
        self.encoders = nn.ModuleList()
        for _ in range(2 if mode == 'direct_fusion' else 1):
            backbone = backbone_class(num_classes=400)
            state = {key: value for key, value in pretrained_state.items()
                     if not key.startswith('logits.')}
            missing, unexpected = backbone.load_state_dict(state, strict=False)
            if unexpected or any(not key.startswith('logits.') for key in missing):
                raise RuntimeError(f'I3D weight mismatch: {missing}, {unexpected}')
            self.encoders.append(backbone)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(1024 * len(self.encoders), 7)

    @staticmethod
    def encode(backbone, video):
        for name in backbone.VALID_ENDPOINTS:
            if name in backbone.end_points:
                video = backbone._modules[name](video)
        return video.mean((2, 3, 4))

    def forward(self, road, cabin):
        if self.mode == 'direct_fusion':
            features = [self.encode(self.encoders[0], road), self.encode(self.encoders[1], cabin)]
        else:
            features = [self.encode(self.encoders[0], road if self.mode == 'road_only' else cabin)]
        return self.classifier(self.dropout(torch.cat(features, -1)))
