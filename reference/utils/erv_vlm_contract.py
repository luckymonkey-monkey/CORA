"""Pure helpers for the strict two-stage ERV VLM training contract."""

import torch
import torch.nn.functional as F


def response_regression_loss(
    predicted_scores,
    target_scores,
    frame_labels=None,
    risk_free_only=False,
):
    """Weighted response loss, optionally identified only on C_t == 0."""
    score_dim = target_scores.shape[-1]
    weight = torch.ones(score_dim, device=predicted_scores.device)
    if score_dim == 12:
        weight[:4] = 2.0
        weight[4:6] = 1.5
        weight[6:8] = 1.5
        weight[8:10] = 1.5
        weight[10:12] = 1.0
    else:
        weight[:5] = 2.0
        weight[5:8] = 1.5
        weight[20:22] = 1.5
        weight[22:27] = 1.5
        weight[36:38] = 0.3
        weight[38:40] = 0.5
    huber = F.smooth_l1_loss(
        predicted_scores,
        target_scores,
        reduction="none",
        beta=1.0,
    )
    per_frame = (huber * weight).sum(dim=-1) / score_dim
    if not risk_free_only:
        return per_frame.mean()
    if frame_labels is None:
        raise ValueError("frame_labels are required for risk-free response loss")
    mask = (frame_labels == 0).to(per_frame.dtype)
    if mask.shape != per_frame.shape:
        raise ValueError(
            f"frame-label shape {tuple(mask.shape)} does not match "
            f"response-loss shape {tuple(per_frame.shape)}"
        )
    return (per_frame * mask).sum() / mask.sum().clamp(min=1.0)


def is_expectation_parameter(name):
    return (
        ("backbone" in name and "lora_" in name)
        or name.startswith("outer_proj.")
        or name.startswith("behavior_predictor.")
        or name == "response_context_prior"
    )


def is_risk_parameter(name):
    return (
        name.startswith("state_encoder.")
        or name.startswith("state_gate.")
        or name == "state_default"
        or name.startswith("mismatch_detector.")
        or name.startswith("mismatch_fusion_encoder.")
        or name.startswith("fusion.")
        or (
            name.startswith("risk_classifier.")
            and not name.startswith("risk_classifier.ttc_head.")
        )
    )


def trainable_in_phase(name, phase):
    if phase == "joint":
        return None
    if phase == "expectation":
        return is_expectation_parameter(name)
    if phase == "risk":
        return is_risk_parameter(name)
    raise ValueError(f"unknown training phase: {phase}")
