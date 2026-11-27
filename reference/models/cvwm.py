"""
Cross-View Driving World Model (CVWM) - v2

A bidirectional cross-view world model that jointly models driver behavior
and road conditions for collision risk prediction.

Key architectural innovations (informed by 2024-2025 top-venue papers):

1. Hierarchical Temporal Modeling (inspired by Epona ICCV 2025, LAW ICLR 2025):
   - Local: 1D temporal convolution for short-range dynamics
   - Global: Causal transformer for long-range dependencies

2. Gated Cross-View Interaction (inspired by MMTL-UniAD CVPR 2025):
   - Bidirectional cross-attention with information bottleneck
   - Gating mechanism to control information flow between views

3. Bidirectional Cross-View Prediction (novel):
   - Outer→Inner: predict driver behavior from road conditions
   - Inner→Outer: predict road saliency from driver attention
   - Prediction mismatch = anomaly signal

4. Contrastive Cross-View Alignment (inspired by Look Both Ways ECCV 2022):
   - Temporal contrastive loss aligns inner-outer representations
   - Matched pairs (same timestep) should be closer than mismatched

5. Multi-Task Risk Assessment:
   - Frame & video-level classification with Focal Loss
   - Time-to-collision regression
   - Mismatch-based anomaly detection

References:
- MMTL-UniAD (CVPR 2025): multi-modal multi-task unified framework
- Look Both Ways (ECCV 2022): self-supervised gaze-saliency alignment
- LAW (ICLR 2025): latent world model with multi-view cross-attention
- OccWorld (ECCV 2024): VQ-VAE tokenizer + autoregressive transformer
- CAMERA (arXiv 2025): hierarchical fusion for risk anticipation
- Epona (ICCV 2025): hybrid autoregressive + diffusion world model
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoders import VisualEncoder, StateEncoder, InnerScoreEncoder
from .heads import (
    BehaviorPredictor, LatentPredictor, RiskClassifier, MismatchDetector,
    BehaviorClassifier, CollisionTypeClassifier, AutoregressiveLatentPredictor,
    RiskForecaster, CausalRiskDecomposition, VehicleStateForecaster,
    GazeRoadConsistency, RiskConditionedBehaviorPredictor,
)


# ============================================================================
# Temporal Modules
# ============================================================================

class LocalTemporalConv(nn.Module):
    """
    Local temporal convolution for capturing short-range dynamics.
    Uses causal (left-padded) convolutions so each frame only sees past frames.
    """

    def __init__(self, dim, kernel_size=3, dropout=0.1):
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, kernel_size, padding=0, groups=1)
        self.pad_size = kernel_size - 1  # causal padding
        self.norm = nn.LayerNorm(dim)
        self.gate = nn.Sequential(
            nn.Conv1d(dim, dim, 1),
            nn.Sigmoid(),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """x: [B, T, D] -> [B, T, D]"""
        residual = x
        x = x.transpose(1, 2)  # [B, D, T]
        # Causal padding
        x = F.pad(x, (self.pad_size, 0))
        h = self.conv(x)  # [B, D, T]
        g = self.gate(h)
        x = h * g
        x = x.transpose(1, 2)  # [B, T, D]
        x = self.dropout(x)
        return self.norm(x + residual)


class CausalSelfAttention(nn.Module):
    """Causal multi-head self-attention for temporal modeling."""

    def __init__(self, dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x):
        """x: [B, T, D]"""
        T = x.size(1)
        causal_mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        h, _ = self.attn(x, x, x, attn_mask=causal_mask)
        x = self.norm1(x + h)
        x = self.norm2(x + self.ffn(x))
        return x


class HierarchicalTemporalEncoder(nn.Module):
    """
    Hierarchical temporal modeling:
    - Layer 1: Local 1D convolution (short-range, ~3 frames)
    - Layer 2: Causal self-attention (long-range, full sequence)

    This separates short-term motion patterns from long-term temporal
    reasoning, similar to how Epona (ICCV 2025) separates spatial
    and temporal processing.
    """

    def __init__(self, dim, num_heads=8, n_local_layers=2, n_global_layers=2, dropout=0.1):
        super().__init__()
        self.local_layers = nn.ModuleList([
            LocalTemporalConv(dim, kernel_size=3, dropout=dropout)
            for _ in range(n_local_layers)
        ])
        self.global_layers = nn.ModuleList([
            CausalSelfAttention(dim, num_heads, dropout)
            for _ in range(n_global_layers)
        ])

    def forward(self, x):
        """x: [B, T, D] -> [B, T, D]"""
        for layer in self.local_layers:
            x = layer(x)
        for layer in self.global_layers:
            x = layer(x)
        return x


# ============================================================================
# Cross-View Interaction Modules
# ============================================================================

class GatedCrossViewAttention(nn.Module):
    """
    Gated bidirectional cross-view attention.

    Key design (inspired by MMTL-UniAD CVPR 2025):
    - Bidirectional: outer↔inner exchange information
    - Gated: learned gate controls how much cross-view info to incorporate
    - Information bottleneck: cross-attention through a compressed space

    The gating is crucial: during normal driving, inner and outer views
    should be strongly coupled. During anomalous situations (distracted
    driver), the gate should learn to detect the decoupling.
    """

    def __init__(self, dim, bottleneck_dim=None, num_heads=8, dropout=0.1):
        super().__init__()
        bottleneck_dim = bottleneck_dim or dim // 2

        # Compress to bottleneck before cross-attention
        self.outer_compress = nn.Linear(dim, bottleneck_dim)
        self.inner_compress = nn.Linear(dim, bottleneck_dim)

        # Cross-attention in bottleneck space
        self.outer_to_inner = nn.MultiheadAttention(
            bottleneck_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.inner_to_outer = nn.MultiheadAttention(
            bottleneck_dim, num_heads, dropout=dropout, batch_first=True
        )

        # Expand back
        self.outer_expand = nn.Linear(bottleneck_dim, dim)
        self.inner_expand = nn.Linear(bottleneck_dim, dim)

        # Gating: controls how much cross-view info to incorporate
        self.outer_gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid(),
        )
        self.inner_gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid(),
        )

        # Layer norms
        self.norm_outer = nn.LayerNorm(dim)
        self.norm_inner = nn.LayerNorm(dim)

        # FFN
        self.ffn_outer = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim * 4, dim), nn.Dropout(dropout),
        )
        self.ffn_inner = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim * 4, dim), nn.Dropout(dropout),
        )
        self.norm_ffn_outer = nn.LayerNorm(dim)
        self.norm_ffn_inner = nn.LayerNorm(dim)

    def forward(self, outer_feat, inner_feat):
        """
        Args:
            outer_feat, inner_feat: [B, T, D]
        Returns:
            updated_outer, updated_inner: [B, T, D]
            coupling_score: [B, T] how strongly the views are coupled
        """
        # Compress
        o_comp = self.outer_compress(outer_feat)  # [B, T, D//2]
        i_comp = self.inner_compress(inner_feat)

        # Cross-attend
        o2i, _ = self.outer_to_inner(o_comp, i_comp, i_comp)
        i2o, _ = self.inner_to_outer(i_comp, o_comp, o_comp)

        # Expand
        o2i = self.outer_expand(o2i)  # [B, T, D]
        i2o = self.inner_expand(i2o)

        # Gated fusion
        o_gate = self.outer_gate(torch.cat([outer_feat, o2i], dim=-1))
        i_gate = self.inner_gate(torch.cat([inner_feat, i2o], dim=-1))

        outer_updated = self.norm_outer(outer_feat + o_gate * o2i)
        inner_updated = self.norm_inner(inner_feat + i_gate * i2o)

        # FFN
        outer_updated = self.norm_ffn_outer(outer_updated + self.ffn_outer(outer_updated))
        inner_updated = self.norm_ffn_inner(inner_updated + self.ffn_inner(inner_updated))

        # Coupling score (how strongly the views interact)
        coupling = (o_gate.mean(dim=-1) + i_gate.mean(dim=-1)) / 2  # [B, T]

        return outer_updated, inner_updated, coupling


# ============================================================================
# Driver-WM Style: Gated Causal Injection (arXiv:2605.05092)
# Unidirectional external→internal coupling for comparison experiments
# ============================================================================

class GatedCausalInjection(nn.Module):
    """
    Gated Causal Injection module adapted from Driver-WM (Chi et al., 2026).

    Unlike our bidirectional GatedCrossViewAttention, this enforces a strict
    directional coupling: external (outer) → internal (inner).

    The key insight: external driving events should causally influence driver
    state, but not vice versa. A learned vector gate modulates how much
    external context perturbs the internal representation.

    Formula:
        m_t = CrossAttn(z_int_history, z_ext_history)     # context summary
        z_tilde = f_int(z_int_t)                          # internal transition
        g_t = sigmoid(MLP(z_ext_t))                       # vector gate
        z_int_next = (1 - g_t) * z_tilde + g_t * m_t     # gated injection
    """

    def __init__(self, dim, num_heads=8, dropout=0.1):
        super().__init__()
        # Cross-attention: internal queries, external keys/values
        self.context_attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )
        self.context_norm = nn.LayerNorm(dim)

        # Internal transition predictor
        self.internal_transition = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.transition_norm = nn.LayerNorm(dim)

        # Vector gate: external → gate values
        self.gate_mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
            nn.Sigmoid(),
        )

        # Output FFN
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )
        self.ffn_norm = nn.LayerNorm(dim)

    def forward(self, outer_feat, inner_feat):
        """
        Args:
            outer_feat: [B, T, D] external (road/traffic) features
            inner_feat: [B, T, D] internal (driver) features
        Returns:
            outer_feat: [B, T, D] unchanged (external not modified)
            inner_updated: [B, T, D] updated internal features
            gate_values: [B, T] mean gate activation (coupling indicator)
        """
        # Context summary: inner attends to outer (external→internal)
        m_t, _ = self.context_attn(inner_feat, outer_feat, outer_feat)
        m_t = self.context_norm(m_t)

        # Internal transition
        z_tilde = self.transition_norm(inner_feat + self.internal_transition(inner_feat))

        # Vector gate from external context
        g_t = self.gate_mlp(outer_feat)  # [B, T, D]

        # Gated injection
        inner_updated = (1 - g_t) * z_tilde + g_t * m_t

        # FFN
        inner_updated = self.ffn_norm(inner_updated + self.ffn(inner_updated))

        # Gate values as coupling score
        gate_values = g_t.mean(dim=-1)  # [B, T]

        return outer_feat, inner_updated, gate_values


# ============================================================================
# Contrastive Alignment
# ============================================================================

class CrossViewContrastiveLoss(nn.Module):
    """
    Contrastive loss for cross-view alignment.

    Inspired by Look Both Ways (ECCV 2022):
    - Matched inner-outer pairs (same timestep) should have similar features
    - Mismatched pairs should be dissimilar
    - This enforces the world model to learn meaningful cross-view correspondences

    Uses InfoNCE-style contrastive loss.
    """

    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, outer_feat, inner_feat):
        """
        Args:
            outer_feat: [B, T, D]
            inner_feat: [B, T, D]
        Returns:
            loss: scalar contrastive loss
        """
        B, T, D = outer_feat.shape

        # Normalize
        outer_norm = F.normalize(outer_feat, dim=-1)
        inner_norm = F.normalize(inner_feat, dim=-1)

        # Reshape to [B*T, D]
        outer_flat = outer_norm.reshape(B * T, D)
        inner_flat = inner_norm.reshape(B * T, D)

        # Similarity matrix [B*T, B*T]
        logits = torch.matmul(outer_flat, inner_flat.T) / self.temperature

        # Labels: diagonal elements are positive pairs
        labels = torch.arange(B * T, device=outer_feat.device)

        # Symmetric contrastive loss
        loss_o2i = F.cross_entropy(logits, labels)
        loss_i2o = F.cross_entropy(logits.T, labels)

        return (loss_o2i + loss_i2o) / 2


# ============================================================================
# Focal Loss
# ============================================================================

class FocalLoss(nn.Module):
    """
    Focal Loss for handling extreme class imbalance (2% positive frames).
    Better than weighted BCE for long-tail distributions.
    """

    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        probs = torch.sigmoid(logits)
        pt = probs * targets + (1 - probs) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal_weight = alpha_t * (1 - pt) ** self.gamma
        return (focal_weight * bce).mean()


# ============================================================================
# Main Model
# ============================================================================

# ============================================================================
# Innovation 1: Counterfactual Mismatch Reasoning
# ============================================================================

class CounterfactualMismatchModule(nn.Module):
    """
    Counterfactual reasoning for driver risk contribution.

    Branch A: Risk(actual_behavior, road) → R_actual
    Branch B: Risk(ideal_behavior, road) → R_ideal
    Contribution = R_actual - R_ideal (positive means driver is adding risk)
    """

    def __init__(self, latent_dim=512, inner_score_dim=43, dropout=0.1):
        super().__init__()
        self.score_proj = nn.Sequential(
            nn.Linear(inner_score_dim, latent_dim // 2),
            nn.GELU(),
            nn.LayerNorm(latent_dim // 2),
        )
        self.risk_estimator = nn.Sequential(
            nn.Linear(latent_dim + latent_dim // 2, latent_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim // 2, 1),
        )

    def forward(self, road_feat, actual_scores, predicted_scores):
        """
        Args:
            road_feat: [B, T, D] outer/fused features
            actual_scores: [B, T, 43] observed driver behavior
            predicted_scores: [B, T, 43] predicted "ideal" behavior
        Returns:
            risk_diff: [B, T] positive = driver contributing to risk
            r_actual: [B, T] risk with actual behavior
            r_ideal: [B, T] risk with ideal behavior
        """
        actual_emb = self.score_proj(actual_scores)
        ideal_emb = self.score_proj(predicted_scores)

        ctx_actual = torch.cat([road_feat, actual_emb], dim=-1)
        ctx_ideal = torch.cat([road_feat, ideal_emb], dim=-1)

        r_actual = self.risk_estimator(ctx_actual).squeeze(-1)
        r_ideal = self.risk_estimator(ctx_ideal).squeeze(-1)
        risk_diff = r_actual - r_ideal

        return risk_diff, r_actual, r_ideal


# ============================================================================
# Innovation 2: Asymmetric Bidirectional Gating
# ============================================================================

class AsymmetricBidirectionalGate(nn.Module):
    """
    Bidirectional cross-view interaction with asymmetric gating.

    outer→inner: Causal injection (external events cause driver reactions)
    inner→outer: Weak attention modulation (driver state biases road attention)

    Gate magnitude itself is an anomaly indicator:
    Normal: high gate (driver responds to road)
    Anomaly: low gate (driver ignoring road dangers)
    """

    def __init__(self, dim, num_heads=8, dropout=0.1, use_gating=True):
        super().__init__()
        self.use_gating = use_gating
        # Strong path: outer→inner (causal injection)
        self.o2i_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.o2i_gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid(),
        )
        self.o2i_norm = nn.LayerNorm(dim)

        # Weak path: inner→outer (attention modulation, 0.3x strength)
        self.i2o_proj = nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.GELU(),
            nn.Linear(dim // 4, dim),
            nn.Sigmoid(),
        )
        self.i2o_norm = nn.LayerNorm(dim)
        self.modulation_strength = nn.Parameter(torch.tensor(0.3))

        # FFN
        self.ffn_outer = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim * 2, dim), nn.Dropout(dropout),
        )
        self.ffn_inner = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim * 2, dim), nn.Dropout(dropout),
        )
        self.ffn_norm_o = nn.LayerNorm(dim)
        self.ffn_norm_i = nn.LayerNorm(dim)

    def forward(self, outer_feat, inner_feat):
        # Strong: outer→inner (causal injection)
        o2i_ctx, _ = self.o2i_attn(inner_feat, outer_feat, outer_feat)
        if self.use_gating:
            gate = self.o2i_gate(torch.cat([inner_feat, o2i_ctx], dim=-1))
        else:
            gate = torch.ones_like(o2i_ctx)
        inner_updated = self.o2i_norm(inner_feat + gate * o2i_ctx)

        # Weak: inner→outer (attention modulation)
        modulation = self.i2o_proj(inner_feat)
        if self.use_gating:
            strength = torch.sigmoid(self.modulation_strength)
        else:
            strength = torch.tensor(1.0, device=inner_feat.device)
        outer_updated = self.i2o_norm(outer_feat * (1.0 + strength * (modulation - 0.5)))

        # FFN
        outer_updated = self.ffn_norm_o(outer_updated + self.ffn_outer(outer_updated))
        inner_updated = self.ffn_norm_i(inner_updated + self.ffn_inner(inner_updated))

        coupling = gate.mean(dim=-1)
        return outer_updated, inner_updated, coupling


# ============================================================================
# Innovation 3: Temporal Risk Gradient Field
# ============================================================================

class TemporalRiskGradientField(nn.Module):
    """
    Models risk evolution over time as a gradient field.
    Predicts not just current risk but risk velocity (increasing/decreasing)
    and acceleration (sudden changes). DLT derives from the gradient zero-crossing.
    """

    def __init__(self, latent_dim=512, dropout=0.1):
        super().__init__()
        self.risk_field = nn.Sequential(
            nn.Linear(latent_dim, latent_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim // 2, 3),  # [risk, d_risk/dt, d2_risk/dt2]
        )
        self.temporal_conv = nn.Conv1d(3, 3, kernel_size=3, padding=1, groups=3)

    def forward(self, fused_features):
        """
        Args:
            fused_features: [B, T, D]
        Returns:
            risk_field: [B, T, 3] = [risk_level, risk_velocity, risk_acceleration]
            risk_gradient: [B, T] = risk velocity (positive = increasing risk)
        """
        raw = self.risk_field(fused_features)
        smoothed = self.temporal_conv(raw.transpose(1, 2)).transpose(1, 2)
        risk_gradient = smoothed[:, :, 1]
        return smoothed, risk_gradient


# ============================================================================
# Innovation 4: Multi-Scale Behavior-Risk Entanglement
# ============================================================================

class MultiScaleBehaviorRisk(nn.Module):
    """
    Models behavior-risk coupling at multiple temporal scales:
    - Short: 1-frame instantaneous (blink, yawn)
    - Medium: 3-frame sustained (phone usage, looking away)
    - Long: 8-frame trend (fatigue accumulation)
    """

    def __init__(self, latent_dim=512, inner_score_dim=43, dropout=0.1):
        super().__init__()
        self.short_conv = nn.Conv1d(inner_score_dim, latent_dim // 4, kernel_size=1)
        self.medium_conv = nn.Conv1d(inner_score_dim, latent_dim // 4, kernel_size=3, padding=1)
        self.long_conv = nn.Conv1d(inner_score_dim, latent_dim // 4, kernel_size=7, padding=3)

        self.scale_weights = nn.Parameter(torch.ones(3) / 3.0)
        self.fusion = nn.Sequential(
            nn.Linear(latent_dim // 4 * 3, latent_dim // 2),
            nn.GELU(),
            nn.LayerNorm(latent_dim // 2),
        )
        self.risk_head = nn.Sequential(
            nn.Linear(latent_dim // 2 + latent_dim, latent_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim // 2, 1),
        )

    def forward(self, inner_scores, road_features):
        """
        Args:
            inner_scores: [B, T, 43]
            road_features: [B, T, D]
        Returns:
            multi_scale_risk: [B, T]
            scale_weights: [3] learned importance per scale
        """
        x = inner_scores.transpose(1, 2)  # [B, 43, T]
        s = self.short_conv(x).transpose(1, 2)
        m = self.medium_conv(x).transpose(1, 2)
        l = self.long_conv(x).transpose(1, 2)

        w = F.softmax(self.scale_weights, dim=0)
        multi = torch.cat([s * w[0], m * w[1], l * w[2]], dim=-1)
        behavior_feat = self.fusion(multi)

        combined = torch.cat([behavior_feat, road_features], dim=-1)
        risk = self.risk_head(combined).squeeze(-1)
        return risk, w


class TemporalPositionalEncoding(nn.Module):
    """Sinusoidal + learnable positional encoding."""

    def __init__(self, dim, max_len=64):
        super().__init__()
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))
        # Learnable component
        self.learnable = nn.Parameter(torch.randn(1, max_len, dim) * 0.02)

    def forward(self, x):
        T = x.size(1)
        return x + self.pe[:, :T] + self.learnable[:, :T]


class CrossViewWorldModel(nn.Module):
    """
    CVWM: Cross-View Driving World Model (v2)

    Full architecture:

    ┌─────────────────────────────────────────────────────┐
    │                    INPUT STREAMS                      │
    │  outer_imgs ──► Visual Encoder ──► outer_feat [B,T,D]│
    │  inner_imgs ──► Visual Encoder ──► inner_feat [B,T,D]│
    │  states     ──► State Encoder  ──► state_feat [B,T,D]│
    │  inner_scores►  Score Encoder  ──► score_feat [B,T,D]│
    └────────────────────┬────────────────────────────────┘
                         │
    ┌────────────────────▼────────────────────────────────┐
    │             TEMPORAL ENCODING                        │
    │  + Positional Encoding + View Type Embeddings        │
    │  + Hierarchical Temporal Conv+Attn per stream        │
    └────────────────────┬────────────────────────────────┘
                         │
    ┌────────────────────▼────────────────────────────────┐
    │         GATED CROSS-VIEW INTERACTION (×N layers)     │
    │  outer ◄──►inner (bidirectional cross-attention)      │
    │  + state injection via addition                      │
    │  + coupling score (anomaly indicator)                │
    └────────────────────┬────────────────────────────────┘
                         │
    ┌────────────────────▼────────────────────────────────┐
    │              MULTI-STREAM FUSION                     │
    │  Gated fusion of outer + inner + state + score       │
    └────────────────────┬────────────────────────────────┘
                         │
    ┌────────────────────▼────────────────────────────────┐
    │            PREDICTION HEADS                          │
    │  ├── Behavior Predictor (outer→inner scores)         │
    │  ├── Latent Predictor (next-frame features)          │
    │  ├── Risk Classifier (frame + video + TTC)           │
    │  └── Mismatch Detector (anomaly from pred error)     │
    └─────────────────────────────────────────────────────┘
    """

    def __init__(self, cfg, outer_only=False, inner_only=False):
        super().__init__()
        mcfg = cfg['model']
        D = mcfg['latent_dim']
        self.latent_dim = D
        self.outer_only = outer_only
        self.inner_only = inner_only
        self.use_cross_attention = mcfg['use_cross_attention'] and not (outer_only or inner_only)
        self.use_temporal = mcfg['use_temporal']
        self.use_state = mcfg['use_state']
        self.use_behavior_loss = mcfg['use_behavior_loss']
        self.use_mismatch = mcfg['use_mismatch']
        self.use_contrastive = mcfg.get('use_contrastive', True)
        self.use_dms_score = mcfg.get('use_dms_score', True)
        self.strict_outer_predictor = mcfg.get('strict_outer_predictor', False)
        self.explicit_mismatch_fusion = mcfg.get('explicit_mismatch_fusion', False)
        self.detach_expected_for_mismatch = mcfg.get(
            'detach_expected_for_mismatch', False
        )

        backbone = mcfg.get('visual_encoder', 'resnet50')

        # ===== Encoders =====
        if not inner_only:
            self.outer_encoder = VisualEncoder(
                backbone=backbone, latent_dim=D,
                pretrained=mcfg.get('pretrained', True),
                freeze=mcfg['freeze_encoder'],
            )
        if not outer_only:
            self.inner_encoder = VisualEncoder(
                backbone=backbone, latent_dim=D,
                pretrained=mcfg.get('pretrained', True),
                freeze=mcfg['freeze_encoder'],
            )

        if self.use_state:
            self.state_encoder = StateEncoder(state_dim=mcfg['state_dim'], latent_dim=D)

        # Inner score encoder (additional driver state signal)
        if not outer_only and self.use_dms_score:
            self.score_encoder = InnerScoreEncoder(
                score_dim=mcfg['inner_score_dim'], latent_dim=D,
            )

        # ===== Temporal =====
        self.temporal_pe = TemporalPositionalEncoding(D)

        # View type embeddings
        self.outer_type_embed = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.inner_type_embed = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.state_type_embed = nn.Parameter(torch.randn(1, 1, D) * 0.02)

        if self.use_temporal:
            n_local = mcfg.get('n_local_layers', 2)
            n_global = mcfg.get('n_global_layers', 2)
            # Separate temporal encoders for each stream
            if not inner_only:
                self.outer_temporal = HierarchicalTemporalEncoder(
                    D, mcfg['num_heads'], n_local, n_global, mcfg['dropout']
                )
            if not outer_only:
                self.inner_temporal = HierarchicalTemporalEncoder(
                    D, mcfg['num_heads'], n_local, n_global, mcfg['dropout']
                )

        # ===== Cross-View Interaction =====
        self.cross_view_mode = mcfg.get('cross_view_mode', 'asymmetric')  # asymmetric | bidirectional | causal_injection
        use_gating = mcfg.get('use_gating', True)
        if self.use_cross_attention:
            n_cv_layers = mcfg.get('n_cross_view_layers', 3)
            if self.cross_view_mode == 'causal_injection':
                self.cross_view_layers = nn.ModuleList([
                    GatedCausalInjection(D, num_heads=mcfg['num_heads'], dropout=mcfg['dropout'])
                    for _ in range(n_cv_layers)
                ])
            elif self.cross_view_mode == 'asymmetric':
                self.cross_view_layers = nn.ModuleList([
                    AsymmetricBidirectionalGate(D, num_heads=mcfg['num_heads'], dropout=mcfg['dropout'], use_gating=use_gating)
                    for _ in range(n_cv_layers)
                ])
            else:
                self.cross_view_layers = nn.ModuleList([
                    GatedCrossViewAttention(D, bottleneck_dim=D // 2, num_heads=mcfg['num_heads'], dropout=mcfg['dropout'])
                    for _ in range(n_cv_layers)
                ])

        # ===== Fusion =====
        n_streams = 0
        if not outer_only and not inner_only:
            n_streams = 2
        else:
            n_streams = 1
        if self.use_state:
            n_streams += 1
        if not outer_only and self.use_dms_score:
            n_streams += 1  # score stream

        self.fusion_gate = nn.Sequential(
            nn.Linear(D * n_streams, n_streams),
            nn.Softmax(dim=-1),
        )
        self.fusion_proj = nn.Sequential(
            nn.Linear(D * n_streams, D),
            nn.GELU(),
            nn.LayerNorm(D),
        )
        self.n_streams = n_streams

        # ===== Prediction Heads =====
        self.risk_classifier = RiskClassifier(D, mcfg['dropout'])

        if self.use_behavior_loss and self.use_dms_score:
            self.behavior_predictor = BehaviorPredictor(D, mcfg['inner_score_dim'], mcfg['dropout'])

        # Latent predictor for self-supervised world model loss
        self.latent_predictor = LatentPredictor(D, n_horizons=1, dropout=mcfg['dropout'])

        if self.use_mismatch and self.use_dms_score and not outer_only and not inner_only:
            self.mismatch_detector = MismatchDetector(
                mcfg['inner_score_dim'], D, mcfg['dropout'],
                use_context_net=mcfg.get('use_context_net', True),
            )
            if self.explicit_mismatch_fusion:
                self.mismatch_risk_fusion = nn.Sequential(
                    nn.LayerNorm(4),
                    nn.Linear(4, 32),
                    nn.GELU(),
                    nn.Dropout(mcfg['dropout']),
                    nn.Linear(32, 1),
                )
                # Start as an exact identity over the existing risk path. The
                # mismatch adapter should earn an incremental correction rather
                # than replacing a useful base logit with random predictions.
                nn.init.zeros_(self.mismatch_risk_fusion[-1].weight)
                nn.init.zeros_(self.mismatch_risk_fusion[-1].bias)

        # Behavior classifier (auxiliary task from fatigue/distract annotations)
        try:
            from data.dataset import NUM_BEHAVIOR_CLASSES
        except ImportError:
            NUM_BEHAVIOR_CLASSES = 6
        self.behavior_classifier = BehaviorClassifier(
            D, num_classes=NUM_BEHAVIOR_CLASSES, dropout=mcfg['dropout']
        )

        # ===== Innovation Modules =====
        self.use_counterfactual = mcfg.get('use_counterfactual', True) and not (outer_only or inner_only)
        self.use_risk_gradient = mcfg.get('use_risk_gradient', True)
        self.use_multiscale_risk = mcfg.get('use_multiscale_risk', True)
        self.use_asymmetric_gate = mcfg.get('use_asymmetric_gate', True)

        if self.use_counterfactual and self.use_behavior_loss:
            self.counterfactual = CounterfactualMismatchModule(
                D, mcfg['inner_score_dim'], mcfg['dropout']
            )

        if self.use_risk_gradient:
            self.risk_gradient_field = TemporalRiskGradientField(D, mcfg['dropout'])

        if self.use_multiscale_risk and not outer_only:
            self.multiscale_risk = MultiScaleBehaviorRisk(
                D, mcfg['inner_score_dim'], mcfg['dropout']
            )

        # ===== Extended Prediction Heads =====
        self.use_collision_type = mcfg.get('use_collision_type', True)
        self.use_risk_forecast = mcfg.get('use_risk_forecast', True)
        self.use_causal_decomposition = mcfg.get('use_causal_decomposition', True) and not (outer_only or inner_only)
        self.use_vehicle_forecast = mcfg.get('use_vehicle_forecast', True) and self.use_state
        self.use_gaze_consistency = mcfg.get('use_gaze_consistency', True) and not inner_only
        self.use_risk_conditioned_behavior = mcfg.get('use_risk_conditioned_behavior', True) and not inner_only

        if self.use_collision_type:
            from data.dataset import NUM_COLLISION_TYPES
            self.collision_type_classifier = CollisionTypeClassifier(
                D, num_classes=NUM_COLLISION_TYPES, dropout=mcfg['dropout']
            )

        if self.use_risk_forecast:
            n_forecast_horizons = mcfg.get('n_forecast_horizons', 5)
            self.ar_latent_predictor = AutoregressiveLatentPredictor(
                D, n_horizons=n_forecast_horizons, dropout=mcfg['dropout']
            )
            self.risk_forecaster = RiskForecaster(
                D, n_horizons=n_forecast_horizons, dropout=mcfg['dropout']
            )

        if self.use_causal_decomposition:
            self.causal_risk_decomposition = CausalRiskDecomposition(D, mcfg['dropout'])

        if self.use_vehicle_forecast:
            self.vehicle_state_forecaster = VehicleStateForecaster(
                D, state_dim=mcfg.get('state_dim', 7), dropout=mcfg['dropout']
            )

        if self.use_gaze_consistency:
            self.gaze_road_consistency = GazeRoadConsistency(D, n_gaze_dims=5, dropout=mcfg['dropout'])

        if self.use_risk_conditioned_behavior:
            self.risk_conditioned_predictor = RiskConditionedBehaviorPredictor(
                D, inner_score_dim=mcfg.get('inner_score_dim', 43),
                n_risk_levels=3, dropout=mcfg['dropout']
            )

        # ===== Uncertainty Weighter (auto-balance losses) =====
        num_loss_tasks = 28
        self.uncertainty_weighter = HomoscedasticUncertaintyWeighter(num_loss_tasks)

        # ===== Losses =====
        self.focal_loss = FocalLoss(alpha=0.25, gamma=2.0)
        if self.use_cross_attention:
            self.contrastive_loss = CrossViewContrastiveLoss(temperature=0.07)

        self._cfg = cfg

    def unfreeze_encoders(self):
        if hasattr(self, 'outer_encoder'):
            self.outer_encoder.unfreeze()
        if hasattr(self, 'inner_encoder'):
            self.inner_encoder.unfreeze()

    def forward(self, batch):
        device = batch['outer_imgs'].device
        B = batch['outer_imgs'].shape[0]
        T = batch['outer_imgs'].shape[1]

        # ===== Encode =====
        streams = []
        outer_feat = inner_feat = state_feat = score_feat = None

        if not self.inner_only:
            outer_feat = self.outer_encoder(batch['outer_imgs'])  # [B, T, D]
            outer_feat = self.temporal_pe(outer_feat) + self.outer_type_embed

        if not self.outer_only:
            inner_feat = self.inner_encoder(batch['inner_imgs'])
            inner_feat = self.temporal_pe(inner_feat) + self.inner_type_embed

        if self.use_state:
            state_feat = self.state_encoder(batch['states'], batch['state_masks'])
            state_feat = self.temporal_pe(state_feat) + self.state_type_embed

        if not self.outer_only and self.use_dms_score:
            score_feat = self.score_encoder(batch['inner_scores'])

        # ===== Temporal Encoding =====
        if self.use_temporal:
            if outer_feat is not None and hasattr(self, 'outer_temporal'):
                outer_feat = self.outer_temporal(outer_feat)
            if inner_feat is not None and hasattr(self, 'inner_temporal'):
                inner_feat = self.inner_temporal(inner_feat)

        # Preserve road-only context before any inner-to-outer interaction.
        # Expected driver response must not observe the actual driver stream.
        predictor_outer_feat = outer_feat

        # ===== Cross-View Interaction =====
        coupling_scores = []
        if self.use_cross_attention and outer_feat is not None and inner_feat is not None:
            # Inject state into both views before cross-attention
            if state_feat is not None:
                outer_feat = outer_feat + 0.1 * state_feat
                inner_feat = inner_feat + 0.1 * state_feat

            for cv_layer in self.cross_view_layers:
                outer_feat, inner_feat, coupling = cv_layer(outer_feat, inner_feat)
                coupling_scores.append(coupling)

        # ===== Fusion =====
        streams = []
        if outer_feat is not None:
            streams.append(outer_feat)
        if inner_feat is not None:
            streams.append(inner_feat)
        if state_feat is not None:
            streams.append(state_feat)
        if score_feat is not None:
            streams.append(score_feat)

        concat = torch.cat(streams, dim=-1)  # [B, T, D*n_streams]

        # Gated fusion (learn to weight different streams)
        gate_weights = self.fusion_gate(concat)  # [B, T, n_streams]
        stacked = torch.stack(streams, dim=-1)   # [B, T, D, n_streams]
        gated = (stacked * gate_weights.unsqueeze(2)).sum(dim=-1)  # [B, T, D]

        # Project fused features
        fused = self.fusion_proj(concat) + gated  # residual

        # ===== Predictions =====
        outputs = {}

        # Risk classification
        frame_risk, video_risk, ttc = self.risk_classifier(fused)
        outputs['frame_risk'] = frame_risk
        outputs['base_frame_risk'] = frame_risk
        outputs['video_risk'] = video_risk
        outputs['ttc'] = ttc

        # Behavior prediction (key world model output)
        if self.use_behavior_loss and self.use_dms_score and hasattr(self, 'behavior_predictor'):
            # Predict inner behavior from outer context only
            if outer_feat is not None and not self.inner_only:
                pred_context = (
                    predictor_outer_feat if self.strict_outer_predictor else outer_feat
                )
                if state_feat is not None:
                    pred_context = pred_context + state_feat
            else:
                pred_context = fused
            pred_inner_scores = self.behavior_predictor(pred_context)
            outputs['pred_inner_scores'] = pred_inner_scores

        # Latent prediction (self-supervised world model)
        latent_preds = self.latent_predictor(fused)
        outputs['latent_preds'] = latent_preds

        # Mismatch detection
        if self.use_mismatch and self.use_dms_score and hasattr(self, 'mismatch_detector'):
            mismatch_context = (
                predictor_outer_feat if self.strict_outer_predictor else outer_feat
            )
            predicted_for_mismatch = outputs.get(
                'pred_inner_scores', batch['inner_scores']
            )
            if self.detach_expected_for_mismatch:
                predicted_for_mismatch = predicted_for_mismatch.detach()
            mismatch_risk, mismatch_mag, temporal_risk = self.mismatch_detector(
                predicted_for_mismatch,
                batch['inner_scores'],
                mismatch_context if mismatch_context is not None else fused,
            )
            outputs['mismatch_risk'] = mismatch_risk
            outputs['mismatch_magnitude'] = mismatch_mag
            outputs['temporal_risk'] = temporal_risk

            if self.explicit_mismatch_fusion and hasattr(self, 'mismatch_risk_fusion'):
                risk_components = torch.stack(
                    [frame_risk, mismatch_risk, temporal_risk, mismatch_mag], dim=-1
                )
                mismatch_correction = self.mismatch_risk_fusion(
                    risk_components
                ).squeeze(-1)
                outputs['frame_risk'] = frame_risk + mismatch_correction

        # Behavior classification (auxiliary)
        outputs['behavior_logits'] = self.behavior_classifier(fused)

        # Coupling scores from cross-view attention
        if coupling_scores:
            outputs['coupling_scores'] = torch.stack(coupling_scores, dim=0).mean(dim=0)

        # Store features for contrastive / latent prediction losses
        if outer_feat is not None:
            outputs['_outer_feat'] = outer_feat
        if inner_feat is not None and self.use_contrastive:
            outputs['_inner_feat'] = inner_feat

        # ===== Innovation 1: Counterfactual Mismatch =====
        if (self.use_counterfactual and self.use_dms_score and hasattr(self, 'counterfactual')
                and 'pred_inner_scores' in outputs):
            road_ctx = (
                predictor_outer_feat if self.strict_outer_predictor else outer_feat
            )
            road_ctx = road_ctx if road_ctx is not None else fused
            risk_diff, r_actual, r_ideal = self.counterfactual(
                road_ctx, batch['inner_scores'], outputs['pred_inner_scores']
            )
            outputs['counterfactual_risk_diff'] = risk_diff
            outputs['counterfactual_r_actual'] = r_actual
            outputs['counterfactual_r_ideal'] = r_ideal

        # ===== Innovation 3: Temporal Risk Gradient Field =====
        if self.use_risk_gradient and hasattr(self, 'risk_gradient_field'):
            risk_field, risk_gradient = self.risk_gradient_field(fused)
            outputs['risk_field'] = risk_field
            outputs['risk_gradient'] = risk_gradient

        # ===== Innovation 4: Multi-Scale Behavior-Risk =====
        if (self.use_multiscale_risk and self.use_dms_score and hasattr(self, 'multiscale_risk')
                and not self.outer_only):
            ms_risk, scale_w = self.multiscale_risk(
                batch['inner_scores'],
                outer_feat if outer_feat is not None else fused,
            )
            outputs['multiscale_risk'] = ms_risk
            outputs['scale_weights'] = scale_w

        # ===== Extended Heads =====

        # Collision type classification
        if self.use_collision_type and hasattr(self, 'collision_type_classifier'):
            outputs['collision_type_logits'] = self.collision_type_classifier(fused)

        # Multi-horizon risk forecasting
        if self.use_risk_forecast and hasattr(self, 'ar_latent_predictor'):
            future_latents = self.ar_latent_predictor(fused)
            outputs['future_latents'] = future_latents
            outputs['future_risks'] = self.risk_forecaster(future_latents)

        # Causal risk decomposition
        if (self.use_causal_decomposition and hasattr(self, 'causal_risk_decomposition')
                and outer_feat is not None and inner_feat is not None):
            s_risk, d_risk, i_risk = self.causal_risk_decomposition(
                outer_feat, inner_feat, fused
            )
            outputs['scene_risk'] = s_risk
            outputs['driver_risk'] = d_risk
            outputs['interaction_risk'] = i_risk

        # Vehicle state forecasting
        if self.use_vehicle_forecast and hasattr(self, 'vehicle_state_forecaster'):
            outputs['predicted_state'] = self.vehicle_state_forecaster(fused)

        # Gaze-road consistency
        if (self.use_gaze_consistency and self.use_dms_score and hasattr(self, 'gaze_road_consistency')
                and outer_feat is not None):
            actual_gaze = batch['inner_scores'][:, :, :5]
            expected_gaze, consistency = self.gaze_road_consistency(
                outer_feat, actual_gaze
            )
            outputs['expected_gaze'] = expected_gaze
            outputs['gaze_consistency'] = consistency

        # Risk-conditioned behavior prediction
        if (self.use_risk_conditioned_behavior and self.use_dms_score
                and hasattr(self, 'risk_conditioned_predictor')
                and outer_feat is not None):
            road_ctx = outer_feat
            if state_feat is not None:
                road_ctx = road_ctx + state_feat
            cond_behavior, risk_level_probs = self.risk_conditioned_predictor(
                road_ctx, outputs['frame_risk'].detach()
            )
            outputs['risk_conditioned_behavior'] = cond_behavior
            outputs['risk_level_probs'] = risk_level_probs

        return outputs


class HomoscedasticUncertaintyWeighter(nn.Module):
    """
    Learnable multi-task loss balancing (Kendall et al., CVPR 2018).
    L_total = sum_i (1/(2*exp(s_i)) * L_i + s_i/2)
    where s_i = log(sigma_i^2) is a learnable parameter.
    """

    def __init__(self, num_tasks):
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(num_tasks))

    def forward(self, losses_list):
        total = 0.0
        weighted = {}
        for i, (name, loss) in enumerate(losses_list):
            precision = torch.exp(-self.log_vars[i])
            total = total + precision * loss + self.log_vars[i] * 0.5
            weighted[name] = (precision * loss).detach().item()
        return total, weighted


_uncertainty_weighter = None


def get_uncertainty_weighter(num_tasks, device):
    global _uncertainty_weighter
    if _uncertainty_weighter is None or _uncertainty_weighter.log_vars.shape[0] != num_tasks:
        _uncertainty_weighter = HomoscedasticUncertaintyWeighter(num_tasks).to(device)
    return _uncertainty_weighter


def compute_loss(outputs, batch, cfg, model=None):
    """
    Compute total loss with homoscedastic uncertainty weighting.
    Each loss is auto-balanced via learnable log-variance parameters.
    """
    tcfg = cfg['training']
    losses = {}
    raw_losses = []
    device = batch['frame_labels'].device
    loss_type = cfg['model'].get('loss_type', 'focal')
    if loss_type == 'bce':
        _bce = nn.BCEWithLogitsLoss()
        def focal(logits, targets):
            return _bce(logits, targets.float())
    else:
        focal = FocalLoss(alpha=0.25, gamma=2.0)

    frame_labels = batch['frame_labels']

    # ===== 1. Risk Classification (Focal Loss) =====
    loss_fr = focal(outputs['frame_risk'], frame_labels)
    raw_losses.append(('loss_frame_risk', loss_fr))

    loss_vr = focal(outputs['video_risk'], batch['video_label'])
    raw_losses.append(('loss_video_risk', loss_vr))

    # ===== 2. Behavior Prediction (Smooth L1 + per-dim weighting) =====
    if 'pred_inner_scores' in outputs:
        pred = outputs['pred_inner_scores']
        target = batch['inner_scores']
        score_dim = target.shape[-1]

        weights = torch.ones(score_dim, device=device)
        weights[0:5] = 2.0    # ems (gaze)
        weights[5:8] = 1.5    # eye
        weights[20:22] = 1.5  # phone
        weights[22:27] = 1.5  # relief/fatigue
        weights[36:38] = 0.3  # eyebrow (large scale, less important for risk)
        weights[38:40] = 0.5  # eyelid (medium scale)

        huber = F.smooth_l1_loss(pred, target, reduction='none', beta=1.0)
        per_frame_huber = (huber * weights).sum(dim=-1) / score_dim
        if tcfg.get('behavior_nonrisk_only', False):
            nonrisk = (frame_labels <= 0).to(per_frame_huber.dtype)
            weighted_huber = (
                (per_frame_huber * nonrisk).sum()
                / nonrisk.sum().clamp_min(1.0)
            )
        else:
            weighted_huber = per_frame_huber.mean()
        raw_losses.append(('loss_behavior', weighted_huber))

    # ===== 3. Latent Prediction (variance-normalized) =====
    if 'latent_preds' in outputs:
        latent_preds = outputs['latent_preds'][0]
        if '_outer_feat' in outputs:
            target_feat = outputs['_outer_feat'].detach()
        else:
            target_feat = latent_preds.detach()

        if target_feat.size(1) > 1:
            pred_shifted = latent_preds[:, :-1]
            target_shifted = target_feat[:, 1:]
            # Variance normalization (from Driver-WM)
            target_var = target_shifted.var() + 1e-8
            loss_latent = F.mse_loss(pred_shifted, target_shifted) / target_var
            raw_losses.append(('loss_latent', loss_latent))

    # ===== 4. Mismatch Risk =====
    if 'mismatch_risk' in outputs:
        raw_losses.append(('loss_mismatch', focal(outputs['mismatch_risk'], frame_labels)))
    if 'temporal_risk' in outputs:
        raw_losses.append(('loss_temporal_risk', focal(outputs['temporal_risk'], frame_labels)))

    # ===== 5. Contrastive Alignment =====
    if '_outer_feat' in outputs and '_inner_feat' in outputs:
        contrastive = CrossViewContrastiveLoss(temperature=0.07)
        raw_losses.append(('loss_contrastive', contrastive(outputs['_outer_feat'], outputs['_inner_feat'])))

    # ===== 6. Behavior Classification =====
    if 'behavior_logits' in outputs and 'behavior_labels' in batch:
        beh_logits = outputs['behavior_logits']
        beh_labels = batch['behavior_labels']
        B, T, C = beh_logits.shape
        loss_cls = F.cross_entropy(
            beh_logits.reshape(B * T, C), beh_labels.reshape(B * T),
            label_smoothing=0.1,
        )
        raw_losses.append(('loss_behavior_cls', loss_cls))

    # ===== 7. Counterfactual Mismatch =====
    if 'counterfactual_risk_diff' in outputs:
        cf_diff = outputs['counterfactual_risk_diff']
        loss_cf = focal(cf_diff, frame_labels)
        raw_losses.append(('loss_counterfactual', loss_cf))

    # ===== 8. Risk Gradient Loss =====
    if 'risk_gradient' in outputs:
        risk_grad = outputs['risk_gradient']
        if frame_labels.size(1) > 1:
            label_grad = frame_labels[:, 1:] - frame_labels[:, :-1]
            loss_rg = F.smooth_l1_loss(risk_grad[:, :-1], label_grad)
            raw_losses.append(('loss_risk_gradient', loss_rg))

    # ===== 9. TTC Supervision =====
    if 'ttc' in outputs and 'ttc_target' in batch and 'ttc_mask' in batch:
        ttc_pred = outputs['ttc']  # [B]
        ttc_target = batch['ttc_target']  # [B, T]
        ttc_mask = batch['ttc_mask']  # [B, T]
        ttc_gt = ttc_target[:, -1]  # use last frame's TTC as video-level target
        mask = ttc_mask[:, -1]  # [B]
        if mask.sum() > 0:
            loss_ttc = F.smooth_l1_loss(
                ttc_pred[mask > 0], ttc_gt[mask > 0], beta=1.0
            )
            raw_losses.append(('loss_ttc', loss_ttc))

    # ===== 10. Collision Type Classification =====
    if 'collision_type_logits' in outputs and 'collision_type' in batch:
        ct_logits = outputs['collision_type_logits']  # [B, num_classes]
        ct_labels = batch['collision_type']  # [B]
        loss_ct = F.cross_entropy(ct_logits, ct_labels, label_smoothing=0.1)
        raw_losses.append(('loss_collision_type', loss_ct))

    # ===== 11. Multi-Horizon Risk Forecasting =====
    if 'future_risks' in outputs:
        future_risks = outputs['future_risks']  # [B, T, K]
        K = future_risks.shape[-1]
        T = frame_labels.shape[1]
        for k in range(K):
            shift = k + 1
            if T > shift:
                pred_k = future_risks[:, :-shift, k]
                target_k = frame_labels[:, shift:]
                loss_fk = focal(pred_k, target_k)
                raw_losses.append((f'loss_forecast_h{k+1}', loss_fk))

    # ===== 12. Causal Risk Decomposition =====
    if 'scene_risk' in outputs and 'driver_risk' in outputs and 'interaction_risk' in outputs:
        s_risk = outputs['scene_risk']
        d_risk = outputs['driver_risk']
        i_risk = outputs['interaction_risk']
        raw_losses.append(('loss_scene_risk', focal(s_risk, frame_labels)))
        raw_losses.append(('loss_driver_risk', focal(d_risk, frame_labels)))
        raw_losses.append(('loss_interaction_risk', focal(i_risk, frame_labels)))
        # Consistency: decomposed risks should sum approximately to total risk
        total_decomposed = s_risk + d_risk + i_risk
        loss_consistency = F.mse_loss(total_decomposed, outputs['frame_risk'].detach())
        raw_losses.append(('loss_decomposition_consistency', loss_consistency))

    # ===== 13. Vehicle State Forecasting =====
    if 'predicted_state' in outputs and 'states' in batch:
        pred_state = outputs['predicted_state']  # [B, T, 7]
        gt_state = batch['states']  # [B, T, 7]
        state_mask = batch['state_masks']  # [B, T]
        if gt_state.size(1) > 1 and state_mask[:, 1:].sum() > 0:
            pred_s = pred_state[:, :-1]
            target_s = gt_state[:, 1:]
            mask_s = state_mask[:, 1:].unsqueeze(-1)
            loss_vs = (F.smooth_l1_loss(pred_s, target_s, reduction='none') * mask_s).sum() / (mask_s.sum() * 7 + 1e-8)
            raw_losses.append(('loss_vehicle_state', loss_vs))

    # ===== 14. Gaze-Road Consistency =====
    if 'expected_gaze' in outputs and 'gaze_consistency' in outputs:
        actual_gaze = batch['inner_scores'][:, :, :5]
        expected_gaze = outputs['expected_gaze']
        actual_prob = F.softmax(actual_gaze, dim=-1)
        loss_gaze_pred = F.kl_div(
            expected_gaze.log().clamp(min=-10), actual_prob, reduction='batchmean'
        )
        raw_losses.append(('loss_gaze_prediction', loss_gaze_pred))
        consistency = outputs['gaze_consistency']
        loss_gaze_risk = focal(-consistency, frame_labels)
        raw_losses.append(('loss_gaze_risk', loss_gaze_risk))

    # ===== 15. Risk-Conditioned Behavior Prediction =====
    if 'risk_conditioned_behavior' in outputs:
        cond_behavior = outputs['risk_conditioned_behavior']  # [B, T, 43]
        target = batch['inner_scores']
        loss_rcb = F.smooth_l1_loss(cond_behavior, target)
        raw_losses.append(('loss_risk_cond_behavior', loss_rcb))

    # ===== Apply Homoscedastic Uncertainty Weighting =====
    use_uncertainty = tcfg.get('use_uncertainty_weighting', True)

    if use_uncertainty and model is not None and hasattr(model, 'uncertainty_weighter'):
        weighter = model.uncertainty_weighter
        if hasattr(model, 'module'):
            weighter = model.module.uncertainty_weighter
        total, _ = weighter(raw_losses)
    else:
        total = sum(loss for _, loss in raw_losses)

    # Record individual losses for logging
    for name, loss in raw_losses:
        losses[name] = loss
    losses['total'] = total

    return losses
