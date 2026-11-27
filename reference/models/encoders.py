"""
Visual and state encoders for CVWM.

Supports multiple backbones:
- ResNet50 (cached on server, good starting point)
- ViT-Small/DINOv2 (needs weight download, better features)
- ConvNeXt (optional alternative)

Inspired by:
- MMTL-UniAD (CVPR 2025): dual-branch multimodal embedding
- LAW (ICLR 2025): multi-view feature extraction
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models


class ResNet50Encoder(nn.Module):
    """ResNet50 backbone with multi-scale feature extraction."""

    def __init__(self, latent_dim=512, pretrained=True):
        super().__init__()
        resnet = tv_models.resnet50(
            weights=tv_models.ResNet50_Weights.DEFAULT if pretrained else None
        )
        # Extract layers for multi-scale features
        self.layer0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.layer1 = resnet.layer1  # 256-d
        self.layer2 = resnet.layer2  # 512-d
        self.layer3 = resnet.layer3  # 1024-d
        self.layer4 = resnet.layer4  # 2048-d
        self.avgpool = resnet.avgpool

        # Multi-scale fusion: combine layer3 + layer4
        self.fusion = nn.Sequential(
            nn.Linear(2048 + 1024, latent_dim),
            nn.GELU(),
            nn.LayerNorm(latent_dim),
        )

    def forward(self, x):
        """x: [B, 3, H, W] -> [B, D]"""
        x = self.layer0(x)
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)      # [B, 1024, 14, 14]
        x4 = self.layer4(x3)      # [B, 2048, 7, 7]

        f3 = F.adaptive_avg_pool2d(x3, 1).flatten(1)  # [B, 1024]
        f4 = self.avgpool(x4).flatten(1)                # [B, 2048]

        return self.fusion(torch.cat([f3, f4], dim=-1))  # [B, D]


class VisualEncoder(nn.Module):
    """
    Visual encoder with support for multiple backbones.
    Handles both single images and temporal sequences.
    """

    def __init__(self, backbone='resnet50', latent_dim=512, pretrained=True, freeze=True):
        super().__init__()
        self.backbone_name = backbone

        if backbone == 'resnet50':
            self.backbone = ResNet50Encoder(latent_dim, pretrained)
        elif backbone.startswith('vit') or backbone.startswith('dino'):
            try:
                import timm
                self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
                bb_dim = self.backbone.num_features
                self.proj = nn.Linear(bb_dim, latent_dim) if bb_dim != latent_dim else nn.Identity()
            except Exception:
                # Fallback to ResNet50 if timm model fails
                print(f"Warning: Failed to load {backbone}, falling back to ResNet50")
                self.backbone = ResNet50Encoder(latent_dim, pretrained)
                self.backbone_name = 'resnet50'
        else:
            raise ValueError(f"Unknown backbone: {backbone}")

        if freeze:
            self._freeze()

    def _freeze(self):
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze(self):
        for param in self.backbone.parameters():
            param.requires_grad = True

    def forward(self, x):
        """
        Args:
            x: [B, 3, H, W] or [B, T, 3, H, W]
        Returns:
            features: [B, D] or [B, T, D]
        """
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            x = x.reshape(B * T, C, H, W)
            feat = self._encode(x)
            return feat.reshape(B, T, -1)
        else:
            return self._encode(x)

    def _encode(self, x):
        if self.backbone_name == 'resnet50':
            return self.backbone(x)
        else:
            feat = self.backbone(x)
            return self.proj(feat)


class StateEncoder(nn.Module):
    """
    Encodes vehicle dynamics (speed + 3-axis acceleration + pedal + turn + riskDist).

    Features:
    - Handles missing state data via learnable default embedding
    - Residual connection for stable gradients
    - Physics-informed: normalizes groups separately
    """

    def __init__(self, state_dim=7, latent_dim=512):
        super().__init__()
        self.state_dim = state_dim
        self.speed_norm = nn.BatchNorm1d(1)
        self.accel_norm = nn.BatchNorm1d(3)
        self.control_norm = nn.BatchNorm1d(3)  # pedal, turn, riskDist

        self.encoder = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Dropout(0.1),
            nn.Linear(256, latent_dim),
            nn.GELU(),
            nn.LayerNorm(latent_dim),
        )

        # Learnable embedding for missing states
        self.default_embedding = nn.Parameter(torch.randn(latent_dim) * 0.02)

        # Gate for mixing encoded state with default
        self.gate = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.Sigmoid(),
        )

    def forward(self, state, state_mask=None):
        """
        Args:
            state: [B, T, 7] or [B, 7]
            state_mask: [B, T] or [B], 1.0=valid, 0.0=missing
        Returns:
            encoded: same shape prefix + [D]
        """
        has_temporal = state.dim() == 3
        if has_temporal:
            B, T, S = state.shape
            state_flat = state.reshape(B * T, S)
        else:
            state_flat = state

        # Normalize groups separately
        speed = self.speed_norm(state_flat[:, :1])
        accel = self.accel_norm(state_flat[:, 1:4])
        control = self.control_norm(state_flat[:, 4:7])
        normed = torch.cat([speed, accel, control], dim=-1)

        encoded = self.encoder(normed)

        if has_temporal:
            encoded = encoded.reshape(B, T, -1)

        if state_mask is not None:
            mask = state_mask.unsqueeze(-1) if state_mask.dim() < encoded.dim() else state_mask.unsqueeze(-1)
            gate = self.gate(encoded)
            encoded = encoded * mask * gate + self.default_embedding * (1.0 - mask)

        return encoded


class InnerScoreEncoder(nn.Module):
    """
    Encodes inner_scores (43-dim driver behavior features) into latent space.
    Used as an additional input stream for richer driver state representation.

    Groups scores by semantic category for structured encoding.
    Score layout (43 dims):
      ems: 5, eye: 3, mouth: 3, glass: 4, mask: 3, smoke: 2, phone: 2,
      relief: 5, quality: 5, smile: 4, eyebrow: 2, eyelid: 2, face_pos: 3
    """

    def __init__(self, score_dim=43, latent_dim=512):
        super().__init__()

        self.category_encoders = nn.ModuleDict({
            'gaze': nn.Linear(5, 64),        # ems_* (0:5)
            'eye': nn.Linear(3, 32),          # eye_* (5:8)
            'mouth': nn.Linear(3, 32),        # mouth_* (8:11)
            'accessory': nn.Linear(9, 64),    # glass(4) + mask(3) + smoke(2) (11:20)
            'phone': nn.Linear(2, 32),        # phone_* (20:22)
            'fatigue': nn.Linear(5, 64),      # relief_* (22:27)
            'quality': nn.Linear(5, 32),      # quality_* (27:32)
            'expression': nn.Linear(4, 32),   # smile_* (32:36)
            'eyebrow': nn.Linear(2, 32),      # eyebrow_r, eyebrow_l (36:38)
            'eyelid': nn.Linear(2, 32),       # eyelid_r, eyelid_l (38:40)
            'face_pos': nn.Linear(3, 32),     # shift_x, shift_y, expand (40:43)
        })

        # 64+32+32+64+32+64+32+32+32+32+32 = 448
        total_dim = 448
        self.fusion = nn.Sequential(
            nn.Linear(total_dim, latent_dim),
            nn.GELU(),
            nn.LayerNorm(latent_dim),
        )

    def forward(self, scores):
        """
        Args:
            scores: [B, T, 43] or [B, 43]
        Returns:
            encoded: same prefix + [D]
        """
        has_temporal = scores.dim() == 3
        if has_temporal:
            B, T, S = scores.shape
            scores = scores.reshape(B * T, S)

        # Split by category
        parts = []
        parts.append(self.category_encoders['gaze'](scores[:, 0:5]))
        parts.append(self.category_encoders['eye'](scores[:, 5:8]))
        parts.append(self.category_encoders['mouth'](scores[:, 8:11]))
        parts.append(self.category_encoders['accessory'](scores[:, 11:20]))
        parts.append(self.category_encoders['phone'](scores[:, 20:22]))
        parts.append(self.category_encoders['fatigue'](scores[:, 22:27]))
        parts.append(self.category_encoders['quality'](scores[:, 27:32]))
        parts.append(self.category_encoders['expression'](scores[:, 32:36]))
        parts.append(self.category_encoders['eyebrow'](scores[:, 36:38]))
        parts.append(self.category_encoders['eyelid'](scores[:, 38:40]))
        parts.append(self.category_encoders['face_pos'](scores[:, 40:43]))

        combined = torch.cat(parts, dim=-1)
        encoded = self.fusion(combined)

        if has_temporal:
            encoded = encoded.reshape(B, T, -1)

        return encoded
