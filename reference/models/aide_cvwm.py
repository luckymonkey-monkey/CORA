"""AIDE-native CVWM head over frozen per-view VLM features."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


TASK_DIMS = {"dbr": 7, "der": 5, "tcr": 3, "vcr": 5}


class AttentionPool(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        weights = self.score(sequence).squeeze(-1).softmax(dim=1)
        return (sequence * weights.unsqueeze(-1)).sum(dim=1)


class AIDECVWM(nn.Module):
    """Context-conditioned response mismatch for AIDE's native tasks.

    Feature order is [front, left, right, incar].  The expected-response path
    consumes only the first three views.  The observed response is encoded from
    the in-cabin view and is introduced only after the prediction is formed.
    """

    def __init__(
        self,
        input_dim: int = 5120,
        hidden_dim: int = 512,
        temporal_layers: int = 2,
        dropout: float = 0.2,
        variant: str = "cvwm",
        observed_steps: int = 5,
        semantic_protocol: str = "recognition",
    ):
        super().__init__()
        if variant not in {"cvwm", "fusion", "outer_only"}:
            raise ValueError(f"unknown AIDE variant {variant!r}")
        if semantic_protocol not in {"recognition", "forecast_5to5"}:
            raise ValueError(
                f"unknown AIDE semantic protocol {semantic_protocol!r}"
            )
        self.variant = variant
        self.hidden_dim = hidden_dim
        self.observed_steps = observed_steps
        self.semantic_protocol = semantic_protocol

        self.feature_proj = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.view_embedding = nn.Parameter(torch.zeros(4, hidden_dim))
        nn.init.normal_(self.view_embedding, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=8,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.outer_temporal = nn.TransformerEncoder(
            encoder_layer, num_layers=temporal_layers
        )
        inner_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=8,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.inner_temporal = nn.TransformerEncoder(
            inner_layer, num_layers=temporal_layers
        )

        self.expected_response = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.mismatch_encoder = nn.Sequential(
            nn.Linear(hidden_dim * 3 + 1, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.fusion_encoder = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )

        self.outer_pool = AttentionPool(hidden_dim)
        self.inner_pool = AttentionPool(hidden_dim)
        self.joint_pool = AttentionPool(hidden_dim)

        self.driver_head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim),
        )
        self.environment_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim),
        )
        self.task_heads = nn.ModuleDict({
            "dbr": nn.Linear(hidden_dim, TASK_DIMS["dbr"]),
            "der": nn.Linear(hidden_dim, TASK_DIMS["der"]),
            "tcr": nn.Linear(hidden_dim, TASK_DIMS["tcr"]),
            "vcr": nn.Linear(hidden_dim, TASK_DIMS["vcr"]),
        })

        self.outer_transition = nn.GRUCell(hidden_dim, hidden_dim)
        self.inner_transition = nn.GRUCell(hidden_dim * 2, hidden_dim)
        self.skeleton_decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 136 * 2),
        )

    def encode_views(self, features: torch.Tensor):
        if features.ndim != 4 or features.shape[2] != 4:
            raise ValueError(
                f"expected [B,T,4,D] features, got {tuple(features.shape)}"
            )
        projected = self.feature_proj(features.float())
        projected = projected + self.view_embedding.view(1, 1, 4, -1)
        outer = projected[:, :, :3].mean(dim=2)
        inner = projected[:, :, 3]
        steps = features.shape[1]
        causal_mask = torch.triu(
            torch.ones(steps, steps, device=features.device, dtype=torch.bool),
            diagonal=1,
        )
        return (
            self.outer_temporal(outer, mask=causal_mask),
            self.inner_temporal(inner, mask=causal_mask),
        )

    def rollout(self, outer: torch.Tensor, inner: torch.Tensor):
        if not 0 < self.observed_steps < outer.shape[1]:
            raise ValueError(
                f"observed_steps must be in [1, T-1], got "
                f"{self.observed_steps} for T={outer.shape[1]}"
            )
        observed = self.observed_steps
        future_steps = outer.shape[1] - observed
        outer_state = outer[:, observed - 1]
        inner_state = inner[:, observed - 1]
        predicted_inner = []
        predicted_outer = []
        for _ in range(future_steps):
            outer_state = self.outer_transition(outer_state, outer_state)
            inner_state = self.inner_transition(
                torch.cat([inner_state, outer_state], dim=-1), inner_state
            )
            predicted_outer.append(outer_state)
            predicted_inner.append(inner_state)
        predicted_inner = torch.stack(predicted_inner, dim=1)
        predicted_outer = torch.stack(predicted_outer, dim=1)
        skeleton_xy = torch.sigmoid(
            self.skeleton_decoder(predicted_inner)
        ).reshape(predicted_inner.shape[0], future_steps, 136, 2)
        return predicted_inner, predicted_outer, skeleton_xy

    def mismatch_features(
        self,
        outer: torch.Tensor,
        inner: torch.Tensor,
    ):
        expected = self.expected_response(outer)
        residual = inner - expected
        cosine_distance = 1.0 - F.cosine_similarity(
            expected, inner, dim=-1
        ).unsqueeze(-1)

        if self.variant == "cvwm":
            joint = self.mismatch_encoder(torch.cat([
                outer,
                inner,
                residual.abs(),
                cosine_distance,
            ], dim=-1))
        elif self.variant == "fusion":
            joint = self.fusion_encoder(torch.cat([outer, inner], dim=-1))
        else:
            joint = outer
        return expected, residual, cosine_distance, joint

    def semantic_pool(
        self,
        outer: torch.Tensor,
        inner: torch.Tensor,
        joint: torch.Tensor,
    ):
        if self.semantic_protocol == "forecast_5to5":
            # Driver-WM evaluates auxiliary semantics at the final rolled-out
            # state. Last-step pooling keeps this comparison protocol-matched.
            return outer[:, -1], inner[:, -1], joint[:, -1]
        return (
            self.outer_pool(outer),
            self.inner_pool(inner),
            self.joint_pool(joint),
        )

    def forward(self, features: torch.Tensor):
        outer, inner = self.encode_views(features)
        predicted_future, predicted_outer, skeleton_xy = self.rollout(
            outer, inner
        )

        expected_actual = self.expected_response(outer)
        if self.semantic_protocol == "forecast_5to5":
            semantic_outer = torch.cat([
                outer[:, :self.observed_steps], predicted_outer
            ], dim=1)
            semantic_inner = torch.cat([
                inner[:, :self.observed_steps], predicted_future
            ], dim=1)
        else:
            semantic_outer = outer
            semantic_inner = inner

        expected, residual, cosine_distance, joint = self.mismatch_features(
            semantic_outer, semantic_inner
        )

        outer_pooled, inner_pooled, joint_pooled = self.semantic_pool(
            semantic_outer, semantic_inner, joint
        )

        if self.variant == "outer_only":
            driver_features = self.driver_head(torch.cat([
                outer_pooled, outer_pooled, joint_pooled
            ], dim=-1))
        else:
            driver_features = self.driver_head(torch.cat([
                inner_pooled, outer_pooled, joint_pooled
            ], dim=-1))
        environment_features = self.environment_head(torch.cat([
            outer_pooled, joint_pooled
        ], dim=-1))

        return {
            "dbr": self.task_heads["dbr"](driver_features),
            "der": self.task_heads["der"](driver_features),
            "tcr": self.task_heads["tcr"](environment_features),
            "vcr": self.task_heads["vcr"](environment_features),
            "expected_response": expected_actual,
            "observed_response": inner,
            "encoded_outer": outer,
            "response_residual": residual,
            "cosine_distance": cosine_distance.squeeze(-1),
            "semantic_expected_response": expected,
            "semantic_outer": semantic_outer,
            "semantic_inner": semantic_inner,
            "predicted_future_inner": predicted_future,
            "predicted_future_outer": predicted_outer,
            "predicted_skeleton_xy": skeleton_xy,
        }
