"""
Prediction heads for CVWM.

Inspired by:
- LAW (ICLR 2025): multi-horizon prediction heads
- CAMERA (arXiv 2025): hierarchical fusion for risk anticipation
- OccWorld (ECCV 2024): VQ-VAE style discrete prediction
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BehaviorPredictor(nn.Module):
    """
    Predicts expected driver behavior (inner_scores) from road context.

    This is the core "world model" output: given what the road looks like,
    what should a normal driver be doing?

    Uses category-specific prediction heads for structured output (43 dims).
    """

    def __init__(self, latent_dim=512, inner_score_dim=43, dropout=0.1):
        super().__init__()
        self.inner_score_dim = inner_score_dim
        # Structured category heads only match the full 43-d layout. Core12
        # and future subsets use a flat regression head with the exact width.
        self.structured = inner_score_dim == 43
        # Shared trunk
        self.trunk = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.GELU(),
            nn.LayerNorm(512),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.LayerNorm(256),
        )

        if not self.structured:
            self.flat_head = nn.Linear(256, inner_score_dim)
            return

        # Category-specific heads (structured prediction)
        self.gaze_head = nn.Sequential(nn.Linear(256, 5), nn.Softmax(dim=-1))       # ems (0:5)
        self.eye_head = nn.Sequential(nn.Linear(256, 3), nn.Softmax(dim=-1))        # eye (5:8)
        self.mouth_head = nn.Sequential(nn.Linear(256, 3), nn.Softmax(dim=-1))      # mouth (8:11)
        self.accessory_head = nn.Sequential(nn.Linear(256, 9), nn.Sigmoid())        # glass+mask+smoke (11:20)
        self.phone_head = nn.Sequential(nn.Linear(256, 2), nn.Softmax(dim=-1))      # phone (20:22)
        self.fatigue_head = nn.Sequential(nn.Linear(256, 5), nn.Softmax(dim=-1))    # relief (22:27)
        self.quality_head = nn.Sequential(nn.Linear(256, 5), nn.Softmax(dim=-1))    # quality (27:32)
        self.expression_head = nn.Sequential(nn.Linear(256, 4), nn.Softmax(dim=-1)) # smile (32:36)
        self.eyebrow_head = nn.Linear(256, 2)                                        # eyebrow (36:38) — raw coordinates, ~26-38
        self.eyelid_head = nn.Linear(256, 2)                                         # eyelid (38:40) — raw coordinates, ~4-9
        self.face_pos_head = nn.Linear(256, 3)                                       # shift_x/y, expand (40:43)

    def forward(self, features):
        """
        Args:
            features: [B, T, D] or [B, D]
        Returns:
            predicted_scores: [B, T, 43] or [B, 43]
        """
        h = self.trunk(features)
        if not self.structured:
            return self.flat_head(h)
        parts = [
            self.gaze_head(h),       # 5
            self.eye_head(h),        # 3
            self.mouth_head(h),      # 3
            self.accessory_head(h),  # 9
            self.phone_head(h),      # 2
            self.fatigue_head(h),    # 5
            self.quality_head(h),    # 5
            self.expression_head(h), # 4
            self.eyebrow_head(h),    # 2
            self.eyelid_head(h),     # 2
            self.face_pos_head(h),   # 3
        ]
        return torch.cat(parts, dim=-1)  # 43


class LatentPredictor(nn.Module):
    """
    Predicts next-frame latent features (self-supervised world model objective).

    Inspired by V-JEPA and LAW:
    - Predict future latent representations, not pixels
    - Multi-horizon prediction at different temporal scales
    """

    def __init__(self, latent_dim=512, n_horizons=3, dropout=0.1):
        super().__init__()
        self.n_horizons = n_horizons

        # Separate predictor for each horizon
        self.predictors = nn.ModuleList([
            nn.Sequential(
                nn.Linear(latent_dim, latent_dim),
                nn.GELU(),
                nn.LayerNorm(latent_dim),
                nn.Dropout(dropout),
                nn.Linear(latent_dim, latent_dim),
            )
            for _ in range(n_horizons)
        ])

    def forward(self, features):
        """
        Args:
            features: [B, T, D]
        Returns:
            predictions: list of [B, T, D] for each horizon
        """
        return [pred(features) for pred in self.predictors]


class RiskClassifier(nn.Module):
    """
    Multi-scale collision risk classifier.

    Features:
    - Frame-level risk with temporal context
    - Video-level risk with attention pooling
    - Auxiliary time-to-collision regression head

    Inspired by Nexar challenge (CVPR 2025 Workshop):
    uses multi-temporal-scale features for robust detection.
    """

    def __init__(self, latent_dim=512, dropout=0.1):
        super().__init__()

        # Frame-level risk with wider receptive field
        self.frame_context = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.frame_head = nn.Linear(256, 1)

        # Video-level with attention pooling (learns to focus on critical moments)
        self.attention_pool = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        self.video_head = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

        # Time-to-collision regression (auxiliary task)
        self.ttc_head = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.GELU(),
            nn.Linear(128, 1),
            nn.Softplus(),  # TTC must be positive
        )

    def forward(self, features):
        """
        Args:
            features: [B, T, D]
        Returns:
            frame_risk: [B, T] logits
            video_risk: [B] logit
            ttc: [B] predicted time-to-collision (seconds)
        """
        # Frame-level
        frame_ctx = self.frame_context(features)
        frame_risk = self.frame_head(frame_ctx).squeeze(-1)  # [B, T]

        # Video-level with attention pooling
        attn_weights = self.attention_pool(features)  # [B, T, 1]
        attn_weights = F.softmax(attn_weights, dim=1)
        video_feat = (features * attn_weights).sum(dim=1)  # [B, D]
        video_risk = self.video_head(video_feat).squeeze(-1)  # [B]

        # TTC prediction
        ttc = self.ttc_head(video_feat).squeeze(-1)  # [B]

        return frame_risk, video_risk, ttc


class MismatchDetector(nn.Module):
    """
    Behavior Mismatch Anomaly Detector.

    Core innovation: measures the discrepancy between predicted (expected)
    driver behavior and actual observed behavior. High mismatch in a
    dangerous road context indicates the driver is not responding
    appropriately to hazards.

    Design:
    - Learnable importance weights per score category
    - Context-aware mismatch: same mismatch is riskier on highway vs parking
    - Temporal mismatch patterns: sustained mismatch is riskier than momentary

    Inspired by:
    - World Models for Anomaly Detection (arXiv 2025): prediction error as anomaly
    - Expert Ensemble (IJRR 2025): behavior prediction consistency
    """

    def __init__(self, inner_score_dim=43, latent_dim=512, dropout=0.1):
        super().__init__()

        # Per-category importance (which behaviors matter most for safety)
        # Higher weight = more important for risk assessment
        self.importance_weights = nn.Parameter(torch.ones(inner_score_dim))

        # Context-aware mismatch assessment
        self.context_net = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.GELU(),
            nn.LayerNorm(128),
        )

        # Mismatch feature encoding
        self.mismatch_encoder = nn.Sequential(
            nn.Linear(inner_score_dim, 128),
            nn.GELU(),
            nn.LayerNorm(128),
        )

        # Combined risk assessment
        self.risk_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

        # Temporal mismatch pattern (1D conv over time)
        self.temporal_pattern = nn.Conv1d(1, 16, kernel_size=3, padding=1)
        self.temporal_head = nn.Sequential(
            nn.Linear(16, 1),
        )

    def forward(self, predicted_scores, actual_scores, context_features):
        """
        Args:
            predicted_scores: [B, T, 36]
            actual_scores: [B, T, 36]
            context_features: [B, T, D] road context
        Returns:
            mismatch_risk: [B, T] risk logits from mismatch
            mismatch_magnitude: [B, T] scalar mismatch values
            temporal_risk: [B, T] risk from temporal mismatch patterns
        """
        # Weighted absolute difference
        weights = F.softmax(self.importance_weights, dim=0)
        diff = (predicted_scores - actual_scores).abs()       # [B, T, 36]
        mismatch_magnitude = (diff * weights).sum(dim=-1)     # [B, T]

        # Context-aware mismatch assessment
        ctx = self.context_net(context_features)              # [B, T, 128]
        mismatch_feat = self.mismatch_encoder(diff)           # [B, T, 128]
        combined = torch.cat([ctx, mismatch_feat], dim=-1)    # [B, T, 256]
        mismatch_risk = self.risk_head(combined).squeeze(-1)  # [B, T]

        # Temporal pattern detection (sustained vs momentary mismatch)
        B, T = mismatch_magnitude.shape
        mm = mismatch_magnitude.unsqueeze(1)  # [B, 1, T]
        tp = self.temporal_pattern(mm)         # [B, 16, T]
        tp = tp.transpose(1, 2)                # [B, T, 16]
        temporal_risk = self.temporal_head(tp).squeeze(-1)  # [B, T]

        return mismatch_risk, mismatch_magnitude, temporal_risk


class BehaviorClassifier(nn.Module):
    """
    Frame-level behavior classification from inner_fatigue_distract annotations.

    Classifies each frame into: normal, 分神, 疲劳, 打电话, 抽烟, 其他
    Serves as auxiliary supervision signal leveraging temporal behavior annotations.
    """

    def __init__(self, latent_dim=512, num_classes=6, dropout=0.1):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, features):
        """
        Args:
            features: [B, T, D]
        Returns:
            logits: [B, T, num_classes]
        """
        return self.classifier(features)


# ============================================================================
# Visual Behavior Prediction (image-based, no DMS dependency)
# ============================================================================


class VisualBehaviorPredictor(nn.Module):
    """
    Predicts expected inner-view latent representation from road context.

    Unlike BehaviorPredictor which outputs 43-dim DMS scores, this operates
    entirely in latent space — predicting what the driver-facing features
    SHOULD look like given the road scene.
    """

    def __init__(self, latent_dim=512, output_dim=256, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.GELU(),
            nn.LayerNorm(512),
            nn.Dropout(dropout),
            nn.Linear(512, output_dim),
            nn.LayerNorm(output_dim),
        )

    def forward(self, outer_features):
        """
        Args:
            outer_features: [B, T, D] road-view features
        Returns:
            predicted_inner: [B, T, output_dim]
        """
        return self.net(outer_features)


class VisualMismatchDetector(nn.Module):
    """
    Detects mismatch between predicted and actual inner-view features
    in latent space. Same structure as MismatchDetector but operates on
    compressed visual features instead of 43-dim DMS scores.
    """

    def __init__(self, inner_dim=256, context_dim=512, dropout=0.1):
        super().__init__()
        self.importance_weights = nn.Parameter(torch.ones(inner_dim))

        self.context_net = nn.Sequential(
            nn.Linear(context_dim, 128),
            nn.GELU(),
            nn.LayerNorm(128),
        )
        self.mismatch_encoder = nn.Sequential(
            nn.Linear(inner_dim, 128),
            nn.GELU(),
            nn.LayerNorm(128),
        )
        self.risk_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )
        self.temporal_pattern = nn.Conv1d(1, 16, kernel_size=3, padding=1)
        self.temporal_head = nn.Linear(16, 1)

    def forward(self, predicted, actual, context_features):
        """
        Args:
            predicted: [B, T, inner_dim] predicted inner latent
            actual: [B, T, inner_dim] actual inner latent (detached)
            context_features: [B, T, D] road context
        Returns:
            mismatch_risk, mismatch_magnitude, temporal_risk: all [B, T]
        """
        weights = F.softmax(self.importance_weights, dim=0)
        diff = (predicted - actual).abs()
        mismatch_magnitude = (diff * weights).sum(dim=-1)

        ctx = self.context_net(context_features)
        mismatch_feat = self.mismatch_encoder(diff)
        combined = torch.cat([ctx, mismatch_feat], dim=-1)
        mismatch_risk = self.risk_head(combined).squeeze(-1)

        B, T = mismatch_magnitude.shape
        mm = mismatch_magnitude.unsqueeze(1)
        tp = self.temporal_pattern(mm)
        tp = tp.transpose(1, 2)
        temporal_risk = self.temporal_head(tp).squeeze(-1)

        return mismatch_risk, mismatch_magnitude, temporal_risk


# ============================================================================
# New Prediction Heads (Extended Framework)
# ============================================================================


class CollisionTypeClassifier(nn.Module):
    """Predict collision object type: 小轿车, 静态障碍物, 骑行人, 大车, 行人, 其他."""

    def __init__(self, latent_dim=512, num_classes=6, dropout=0.1):
        super().__init__()
        self.attention_pool = nn.Sequential(
            nn.Linear(latent_dim, 128), nn.Tanh(), nn.Linear(128, 1),
        )
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, features):
        """
        Args:
            features: [B, T, D]
        Returns:
            logits: [B, num_classes]
        """
        attn = F.softmax(self.attention_pool(features), dim=1)  # [B, T, 1]
        pooled = (features * attn).sum(dim=1)  # [B, D]
        return self.classifier(pooled)


class AutoregressiveLatentPredictor(nn.Module):
    """
    Multi-horizon latent dynamics via autoregressive GRU rollout.

    Extends the simple LatentPredictor with:
    - GRU-based state transition for autoregressive rollout
    - Residual connections to manage error accumulation
    - Learnable decay to reduce confidence at longer horizons
    """

    def __init__(self, latent_dim=512, n_horizons=5, dropout=0.1):
        super().__init__()
        self.n_horizons = n_horizons
        self.latent_dim = latent_dim

        self.transition = nn.GRUCell(latent_dim, latent_dim)
        self.residual_proj = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.LayerNorm(latent_dim),
            nn.Dropout(dropout),
        )
        self.horizon_decay = nn.Parameter(torch.linspace(0.0, -1.0, n_horizons))

    def forward(self, features):
        """
        Args:
            features: [B, T, D]
        Returns:
            future_latents: list of [B, T, D] for each horizon 1..K
        """
        B, T, D = features.shape
        future_latents = []
        decay = torch.sigmoid(self.horizon_decay)

        flat = features.reshape(B * T, D)
        h = flat
        for k in range(self.n_horizons):
            h = self.transition(flat, h)
            residual = self.residual_proj(h)
            h = h + residual
            future = h.reshape(B, T, D) * decay[k]
            future_latents.append(future)

        return future_latents


class RiskForecaster(nn.Module):
    """
    Multi-horizon risk forecasting.

    Takes future latent states from AutoregressiveLatentPredictor
    and predicts collision risk at each future horizon.
    """

    def __init__(self, latent_dim=512, n_horizons=5, dropout=0.1):
        super().__init__()
        self.n_horizons = n_horizons
        self.risk_head = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(self, future_latents):
        """
        Args:
            future_latents: list of [B, T, D] from AutoregressiveLatentPredictor
        Returns:
            future_risks: [B, T, K] risk logits at each horizon
        """
        risks = []
        for z_future in future_latents:
            risk = self.risk_head(z_future).squeeze(-1)  # [B, T]
            risks.append(risk)
        return torch.stack(risks, dim=-1)  # [B, T, K]


class CausalRiskDecomposition(nn.Module):
    """
    Decomposes total risk into scene, driver, and interaction components.

    Total Risk ≈ Scene Risk + Driver Risk + Interaction Risk

    Scene Risk: from road context alone (how dangerous is the road?)
    Driver Risk: from driver state alone (how risky is the driver?)
    Interaction Risk: from cross-view fusion (synergistic risk)
    """

    def __init__(self, latent_dim=512, dropout=0.1):
        super().__init__()
        self.scene_risk = nn.Sequential(
            nn.Linear(latent_dim, 256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, 1),
        )
        self.driver_risk = nn.Sequential(
            nn.Linear(latent_dim, 256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, 1),
        )
        self.interaction_risk = nn.Sequential(
            nn.Linear(latent_dim, 256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(self, outer_feat, inner_feat, fused_feat):
        """
        Args:
            outer_feat: [B, T, D] scene features
            inner_feat: [B, T, D] driver features
            fused_feat: [B, T, D] cross-view fused features
        Returns:
            scene_risk: [B, T]
            driver_risk: [B, T]
            interaction_risk: [B, T]
        """
        s = self.scene_risk(outer_feat).squeeze(-1)
        d = self.driver_risk(inner_feat).squeeze(-1)
        i = self.interaction_risk(fused_feat).squeeze(-1)
        return s, d, i


class VehicleStateForecaster(nn.Module):
    """Predict next-step vehicle state from fused features."""

    def __init__(self, latent_dim=512, state_dim=7, dropout=0.1):
        super().__init__()
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Dropout(dropout),
            nn.Linear(256, state_dim),
        )

    def forward(self, features):
        """
        Args:
            features: [B, T, D]
        Returns:
            predicted_state: [B, T, state_dim]
        """
        return self.predictor(features)


class GazeRoadConsistency(nn.Module):
    """
    Measures alignment between driver gaze and road-demanded attention.

    Predicts expected gaze distribution from road context, compares with
    actual gaze from inner_scores (dims 0-4: ems_normal/left/down/right/ind).
    Low consistency indicates the driver is not attending to relevant hazards.
    """

    def __init__(self, latent_dim=512, n_gaze_dims=5, dropout=0.1):
        super().__init__()
        self.n_gaze_dims = n_gaze_dims
        self.gaze_predictor = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Dropout(dropout),
            nn.Linear(256, n_gaze_dims),
        )
        self.consistency_head = nn.Sequential(
            nn.Linear(n_gaze_dims * 2, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, road_features, actual_gaze):
        """
        Args:
            road_features: [B, T, D]
            actual_gaze: [B, T, 5] (inner_scores[:, :, 0:5])
        Returns:
            expected_gaze: [B, T, 5] predicted gaze distribution
            consistency_score: [B, T] higher = more consistent
        """
        expected = self.gaze_predictor(road_features)
        expected_prob = F.softmax(expected, dim=-1)
        actual_prob = F.softmax(actual_gaze, dim=-1)
        combined = torch.cat([expected_prob, actual_prob], dim=-1)
        consistency = self.consistency_head(combined).squeeze(-1)
        return expected_prob, consistency


class RiskConditionedBehaviorPredictor(nn.Module):
    """
    Predicts how driver behavior changes under different risk levels.

    Models the causal effect: Risk Level → Expected Behavior Change.
    Enables counterfactual analysis: "If risk increases, how should
    the driver's behavior change?"
    """

    def __init__(self, latent_dim=512, inner_score_dim=43, n_risk_levels=3, dropout=0.1):
        super().__init__()
        self.n_risk_levels = n_risk_levels

        self.risk_embedding = nn.Embedding(n_risk_levels, 64)
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim + 64, 512),
            nn.GELU(),
            nn.LayerNorm(512),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, inner_score_dim),
        )
        self.risk_quantizer = nn.Sequential(
            nn.Linear(1, 64),
            nn.GELU(),
            nn.Linear(64, n_risk_levels),
        )

    def forward(self, road_features, risk_scores):
        """
        Args:
            road_features: [B, T, D]
            risk_scores: [B, T] current frame risk logits
        Returns:
            conditioned_behavior: [B, T, 43] predicted behavior under current risk
            risk_level_probs: [B, T, n_risk_levels]
        """
        risk_level_logits = self.risk_quantizer(risk_scores.unsqueeze(-1))
        risk_level_probs = F.softmax(risk_level_logits, dim=-1)  # [B, T, 3]

        risk_emb = torch.matmul(risk_level_probs, self.risk_embedding.weight)  # [B, T, 64]
        features = torch.cat([road_features, risk_emb], dim=-1)
        behavior = self.predictor(features)
        return behavior, risk_level_probs
