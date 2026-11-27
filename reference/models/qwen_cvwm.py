"""
CVWM VLM: Cross-View World Model with any HuggingFace VLM Backbone + LoRA/QLoRA

Supports:
- Qwen3.6-27B (QLoRA 4-bit) — 27B params, ~16GB GPU
- Qwen3-VL-8B (LoRA BF16) — 8B params, ~20GB GPU
- Qwen2.5-VL-7B (LoRA BF16) — 7B params, ~18GB GPU
- Any AutoModelForImageTextToText-compatible VLM
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoProcessor, AutoConfig
from peft import LoraConfig, get_peft_model, TaskType
from utils.erv_vlm_contract import response_regression_loss
from utils.qwen_view_order import split_qwen_view_features

from .heads import (BehaviorPredictor, RiskClassifier, MismatchDetector,
                     VisualBehaviorPredictor, VisualMismatchDetector)


def find_lora_target_modules(model):
    """Auto-detect LoRA target modules from model architecture."""
    target_names = set()
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            short = name.split('.')[-1]
            if short in ('q_proj', 'k_proj', 'v_proj', 'o_proj',
                         'gate_proj', 'up_proj', 'down_proj',
                         'qkv', 'proj', 'fc1', 'fc2',
                         'dense', 'query', 'key', 'value'):
                target_names.add(short)
    if not target_names:
        target_names = {'q_proj', 'v_proj'}
    return list(target_names)

class QwenCVWM(nn.Module):
    """
    Cross-View World Model using any HuggingFace VLM as the multimodal backbone.
    Supports LoRA (BF16) and QLoRA (4-bit) training.
    """

    def __init__(self, cfg, quantized_device=None):
        super().__init__()
        self.cfg = cfg
        model_cfg = cfg['model']

        self.seq_len = model_cfg['seq_len']
        self.inner_score_dim = model_cfg['inner_score_dim']
        self.state_dim = model_cfg['state_dim']
        self.road_first_image_order = cfg.get('data', {}).get(
            'road_first_image_order', False
        )

        backbone_path = model_cfg['backbone']
        load_in_4bit = model_cfg.get('load_in_4bit', False)

        # Load VLM backbone
        load_kwargs = dict(torch_dtype=torch.bfloat16, trust_remote_code=True)

        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            load_kwargs['quantization_config'] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            # In a torchrun process each rank owns one complete NF4 replica.
            # The legacy single-process path keeps automatic model sharding.
            load_kwargs['device_map'] = (
                {"": quantized_device} if quantized_device is not None else "auto"
            )
        else:
            load_kwargs['attn_implementation'] = "sdpa"

        self.backbone = AutoModelForImageTextToText.from_pretrained(
            backbone_path, **load_kwargs
        )

        # Auto-detect hidden size
        bc = self.backbone.config
        if hasattr(bc, 'hidden_size'):
            self.hidden_size = bc.hidden_size
        elif hasattr(bc, 'text_config'):
            self.hidden_size = bc.text_config.hidden_size
        else:
            self.hidden_size = 4096
        self.latent_dim = self.hidden_size

        # Apply LoRA
        lora_cfg = model_cfg['lora']
        target_modules = lora_cfg.get('target_modules', 'auto')
        if target_modules == 'auto':
            target_modules = find_lora_target_modules(self.backbone)

        peft_config = LoraConfig(
            r=lora_cfg['r'],
            lora_alpha=lora_cfg['alpha'],
            lora_dropout=lora_cfg['dropout'],
            target_modules=target_modules,
            bias=lora_cfg.get('bias', 'none'),
            task_type=TaskType.CAUSAL_LM,
        )
        self.backbone = get_peft_model(self.backbone, peft_config)
        # Non-reentrant checkpointing is compatible with native DDP and avoids
        # duplicate-ready gradient hooks on shared transformer parameters.
        self.backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

        for name, param in self.backbone.named_parameters():
            if 'lora_' not in name:
                param.requires_grad = False

        # State encoder (vehicle dynamics: speed + accel[3] + pedal + turn + riskDist = 7)
        self.state_encoder = nn.Sequential(
            nn.Linear(self.state_dim, 128),
            nn.GELU(),
            nn.LayerNorm(128),
            nn.Linear(128, 256),
            nn.GELU(),
            nn.LayerNorm(256),
        )
        self.state_gate = nn.Sequential(
            nn.Linear(256, 256),
            nn.Sigmoid(),
        )
        self.state_default = nn.Parameter(torch.zeros(256))

        self.use_score_behavior = model_cfg.get('use_score_behavior', True)
        self.use_visual_behavior = model_cfg.get('use_visual_behavior', False)
        self.use_stop_gradient = model_cfg.get('use_stop_gradient', True)
        self.use_behavior_predictor = model_cfg.get(
            'use_behavior_predictor', self.use_score_behavior
        )
        self.use_direct_score_fusion = model_cfg.get(
            'use_direct_score_fusion', self.use_score_behavior
        )
        self.context_free_response = model_cfg.get(
            'context_free_response', False
        )
        self.use_mismatch = model_cfg.get('use_mismatch', True)
        self.explicit_mismatch_fusion = model_cfg.get(
            'explicit_mismatch_fusion', False
        )
        self.detach_expected_for_mismatch = model_cfg.get(
            'detach_expected_for_mismatch', False
        )
        if self.use_behavior_predictor and not self.use_score_behavior:
            raise ValueError(
                'use_behavior_predictor requires use_score_behavior=true'
            )
        if self.context_free_response and not self.use_behavior_predictor:
            raise ValueError(
                'context_free_response requires use_behavior_predictor=true'
            )
        if self.use_mismatch and not self.use_behavior_predictor:
            raise ValueError('use_mismatch requires use_behavior_predictor=true')
        if self.use_direct_score_fusion and not self.use_score_behavior:
            raise ValueError(
                'use_direct_score_fusion requires use_score_behavior=true'
            )
        if self.explicit_mismatch_fusion and not self.use_mismatch:
            raise ValueError('explicit_mismatch_fusion requires use_mismatch=true')
        visual_latent_dim = 256

        # Direct observed-score pathway. Strict CVWM disables this shortcut so
        # the response view enters risk prediction only through mismatch.
        if self.use_score_behavior and self.use_direct_score_fusion:
            self.score_encoder = nn.Sequential(
                nn.Linear(self.inner_score_dim, 128),
                nn.GELU(),
                nn.LayerNorm(128),
                nn.Linear(128, 256),
                nn.GELU(),
                nn.LayerNorm(256),
            )

        if self.explicit_mismatch_fusion:
            self.mismatch_fusion_encoder = nn.Sequential(
                nn.Linear(self.inner_score_dim + 3, 128),
                nn.GELU(),
                nn.LayerNorm(128),
                nn.Linear(128, 256),
                nn.GELU(),
                nn.LayerNorm(256),
            )

        # Cross-view feature extractors
        self.outer_proj = nn.Linear(self.hidden_size, self.hidden_size)
        self.inner_proj = nn.Linear(self.hidden_size, self.hidden_size)

        # Visual behavior modules (predict inner latent from outer features)
        if self.use_visual_behavior:
            self.visual_behavior_predictor = VisualBehaviorPredictor(
                latent_dim=self.hidden_size,
                output_dim=visual_latent_dim,
                dropout=model_cfg['dropout'],
            )
            self.inner_compress = nn.Sequential(
                nn.Linear(self.hidden_size, visual_latent_dim),
                nn.LayerNorm(visual_latent_dim),
            )
            self.visual_mismatch_detector = VisualMismatchDetector(
                inner_dim=visual_latent_dim,
                context_dim=self.hidden_size,
                dropout=model_cfg['dropout'],
            )
            self.inner_feat_proj = nn.Sequential(
                nn.Linear(self.hidden_size, 256),
                nn.GELU(),
                nn.LayerNorm(256),
            )

        # Fusion: dynamic input dim based on config
        fusion_input_dim = self.hidden_size + 256  # outer + state
        if self.use_score_behavior and self.use_direct_score_fusion:
            fusion_input_dim += 256  # + score_feat
        if self.explicit_mismatch_fusion:
            fusion_input_dim += 256  # + expected-observed mismatch
        if self.use_visual_behavior:
            fusion_input_dim += 256  # + inner_feat_proj

        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, self.hidden_size),
            nn.GELU(),
            nn.LayerNorm(self.hidden_size),
            nn.Dropout(model_cfg['dropout']),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
        )

        # Score-based prediction heads (only when using DMS scores)
        if self.use_score_behavior and self.use_behavior_predictor:
            self.behavior_predictor = BehaviorPredictor(
                latent_dim=self.hidden_size,
                inner_score_dim=self.inner_score_dim,
                dropout=model_cfg['dropout'],
            )
            if self.context_free_response:
                # This learned global prior preserves the predictor architecture
                # while removing road conditioning from the expected response.
                self.response_context_prior = nn.Parameter(
                    torch.zeros(self.hidden_size)
                )
            if self.use_mismatch:
                self.mismatch_detector = MismatchDetector(
                    inner_score_dim=self.inner_score_dim,
                    latent_dim=self.hidden_size,
                    dropout=model_cfg['dropout'],
                )

        # H8: cross-view gaze x outer-danger mismatch (gated by use_gaze_danger)
        self.use_gaze_danger = model_cfg.get('use_gaze_danger', False)
        if self.use_gaze_danger:
            from .heads import GazeDangerMismatch
            self.gaze_danger_head = GazeDangerMismatch(
                latent_dim=self.hidden_size,
                dropout=model_cfg['dropout'],
            )
            self.gaze_indices = tuple(
                model_cfg.get('gaze_indices_in_inner_scores', (0, 1, 2, 3))
            )

        self.risk_classifier = RiskClassifier(
            latent_dim=self.hidden_size,
            dropout=model_cfg['dropout'],
        )
        # The Qwen dataset/training objective currently has no TTC target or
        # TTC loss. Leaving this auxiliary head trainable creates four dead
        # parameters and makes native DDP fail on its second forward pass.
        for param in self.risk_classifier.ttc_head.parameters():
            param.requires_grad_(False)

        # Behavior classifier (auxiliary: fatigue/distract frame-level classification)
        try:
            from data.dataset import NUM_BEHAVIOR_CLASSES
        except ImportError:
            NUM_BEHAVIOR_CLASSES = 6
        self.behavior_classifier = nn.Sequential(
            nn.Linear(self.hidden_size, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Dropout(model_cfg['dropout']),
            nn.Linear(256, NUM_BEHAVIOR_CLASSES),
        )

        # Contrastive loss projection heads
        self.outer_contrast_proj = nn.Sequential(
            nn.Linear(self.hidden_size, 256),
            nn.GELU(),
            nn.Linear(256, 128),
        )
        self.inner_contrast_proj = nn.Sequential(
            nn.Linear(self.hidden_size, 256),
            nn.GELU(),
            nn.Linear(256, 128),
        )

        # ===== v3 KD heads (supervised by Qwen3.6-27B teacher GT JSONL) =====
        # Off by default; turn on with `cfg.model.use_kd_heads: true`.
        self.use_kd_heads = model_cfg.get('use_kd_heads', False)
        if self.use_kd_heads:
            num_consis_classes = model_cfg.get('num_consis_classes', 4)
            num_objtypes = model_cfg.get('num_objtypes', 5)
            kd_hidden = 256

            self.consistency_head = nn.Sequential(
                nn.Linear(self.hidden_size, kd_hidden),
                nn.GELU(),
                nn.LayerNorm(kd_hidden),
                nn.Dropout(model_cfg['dropout']),
                nn.Linear(kd_hidden, num_consis_classes),
            )
            self.dlt_regressor = nn.Sequential(
                nn.Linear(self.hidden_size, kd_hidden),
                nn.GELU(),
                nn.LayerNorm(kd_hidden),
                nn.Dropout(model_cfg['dropout']),
                nn.Linear(kd_hidden, 1),
            )
            self.objtype_classifier = nn.Sequential(
                nn.Linear(self.hidden_size, kd_hidden),
                nn.GELU(),
                nn.LayerNorm(kd_hidden),
                nn.Dropout(model_cfg['dropout']),
                nn.Linear(kd_hidden, num_objtypes),
            )

    def get_trainable_params(self):
        """Return trainable parameter count breakdown."""
        lora_params = sum(
            p.numel() for n, p in self.backbone.named_parameters()
            if 'lora_' in n and p.requires_grad
        )
        head_modules = [
            self.state_encoder, self.fusion,
            self.outer_proj, self.inner_proj,
            self.risk_classifier, self.outer_contrast_proj,
            self.inner_contrast_proj, self.behavior_classifier,
        ]
        if self.use_score_behavior and self.use_direct_score_fusion:
            head_modules.append(self.score_encoder)
        if self.use_score_behavior and self.use_behavior_predictor:
            head_modules.append(self.behavior_predictor)
            if self.use_mismatch:
                head_modules.append(self.mismatch_detector)
        if self.explicit_mismatch_fusion:
            head_modules.append(self.mismatch_fusion_encoder)
        if self.use_gaze_danger:
            head_modules.append(self.gaze_danger_head)
        if self.use_visual_behavior:
            head_modules.extend([self.visual_behavior_predictor, self.inner_compress,
                                 self.visual_mismatch_detector, self.inner_feat_proj])
        if self.use_kd_heads:
            head_modules.extend([self.consistency_head, self.dlt_regressor,
                                 self.objtype_classifier])
        head_params = sum(
            sum(p.numel() for p in module.parameters() if p.requires_grad)
            for module in head_modules
        )
        if self.context_free_response:
            head_params += self.response_context_prior.numel()
        return {
            'lora': lora_params,
            'heads': head_params,
            'total_trainable': lora_params + head_params,
            'total': sum(p.numel() for p in self.parameters()),
            'hidden_size': self.hidden_size,
        }

    def extract_backbone_features(self, input_ids, attention_mask, pixel_values=None,
                                  image_grid_thw=None, mm_token_type_ids=None, **kwargs):
        """
        Run VLM backbone and extract last hidden states.

        Returns: [B, seq_len, hidden_size]
        """
        fwd_kwargs = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        if pixel_values is not None:
            fwd_kwargs['pixel_values'] = pixel_values
        if image_grid_thw is not None:
            fwd_kwargs['image_grid_thw'] = image_grid_thw
        if mm_token_type_ids is not None:
            fwd_kwargs['mm_token_type_ids'] = mm_token_type_ids

        outputs = self.backbone(**fwd_kwargs)
        hidden_states = outputs.hidden_states[-1]  # [B, seq_len, D]
        return hidden_states

    def pool_image_features(self, hidden_states, image_positions, batch_size, n_images):
        """
        Pool hidden states at image token positions to get per-image features.

        Args:
            hidden_states: [B, seq_len, D]
            image_positions: list of lists, each inner list has (start, end) per image
            batch_size: B
            n_images: T*2 (outer+inner interleaved)
        Returns:
            [B, n_images, D]
        """
        D = hidden_states.shape[-1]
        features = torch.zeros(batch_size, n_images, D,
                              device=hidden_states.device, dtype=hidden_states.dtype)

        for b in range(batch_size):
            for img_idx, (start, end) in enumerate(image_positions[b]):
                if img_idx >= n_images:
                    break
                if start < end and end <= hidden_states.shape[1]:
                    features[b, img_idx] = hidden_states[b, start:end].mean(dim=0)

        return features

    def forward(self, batch):
        """
        Forward pass.

        Args:
            batch: dict with keys from QwenCVWMDataset collate_fn:
                - input_ids: [B, L]
                - attention_mask: [B, L]
                - pixel_values: preprocessed image tensors (format depends on processor)
                - image_grid_thw: grid info (if applicable)
                - image_positions: list[list[tuple]] - per-batch, per-image (start, end)
                - states: [B, T, 4]
                - state_masks: [B, T]
                - inner_scores: [B, T, 36]
                - frame_labels: [B, T]
                - video_label: [B]
        """
        B = batch['states'].shape[0]
        T = batch['states'].shape[1]

        # 1. Extract backbone features
        hidden_states = self.extract_backbone_features(
            input_ids=batch['input_ids'],
            attention_mask=batch['attention_mask'],
            pixel_values=batch.get('pixel_values'),
            image_grid_thw=batch.get('image_grid_thw'),
            mm_token_type_ids=batch.get('mm_token_type_ids'),
        )

        # 2. Pool image features: [B, T*2, D]
        n_images = T * 2
        img_features = self.pool_image_features(
            hidden_states, batch['image_positions'], B, n_images
        )

        # Strict runs place every road image before every driver image so a
        # causal road token cannot attend to an earlier observed response.
        outer_pooled, inner_pooled = split_qwen_view_features(
            img_features,
            T,
            road_first_image_order=self.road_first_image_order,
        )
        outer_features = self.outer_proj(outer_pooled)  # [B, T, D]
        inner_features = self.inner_proj(inner_pooled)  # [B, T, D]

        # 3. Encode state
        states = batch['states']
        state_masks = batch['state_masks']
        state_encoded = self.state_encoder(states)
        gate = self.state_gate(state_encoded)
        default = self.state_default.unsqueeze(0).unsqueeze(0).expand(B, T, -1)
        state_feat = state_masks.unsqueeze(-1) * (gate * state_encoded) + \
                     (1 - state_masks.unsqueeze(-1)) * default

        # 4. Encode observed DMS scores only for the direct-fusion pathway.
        if self.use_score_behavior and self.use_direct_score_fusion:
            score_feat = self.score_encoder(batch['inner_scores'])

        # 5. Visual behavior prediction (image-based, no DMS dependency)
        if self.use_visual_behavior:
            pred_inner_latent = self.visual_behavior_predictor(outer_features)
            inner_for_target = inner_features.detach() if self.use_stop_gradient else inner_features
            actual_inner_latent = self.inner_compress(inner_for_target)
            vis_mm_risk, vis_mm_mag, vis_temp_risk = self.visual_mismatch_detector(
                pred_inner_latent, actual_inner_latent, outer_features
            )
            inner_feat_for_fusion = self.inner_feat_proj(inner_features)

        # 6. Predict the road-conditioned expected response before fusion.
        if self.use_score_behavior and self.use_behavior_predictor:
            response_context = outer_features
            if self.context_free_response:
                response_context = self.response_context_prior.view(1, 1, -1).expand(
                    B, T, -1
                )
            predicted_scores = self.behavior_predictor(response_context)
            if self.use_mismatch:
                expected_for_mismatch = (
                    predicted_scores.detach()
                    if self.detach_expected_for_mismatch
                    else predicted_scores
                )
                mismatch_risk, mismatch_mag, temporal_risk = self.mismatch_detector(
                    expected_for_mismatch, batch['inner_scores'], outer_features
                )
                if self.explicit_mismatch_fusion:
                    response_delta = (
                        expected_for_mismatch - batch['inner_scores']
                    ).abs()
                    mismatch_inputs = torch.cat(
                        [
                            response_delta,
                            mismatch_mag.unsqueeze(-1),
                            torch.sigmoid(mismatch_risk).unsqueeze(-1),
                            torch.sigmoid(temporal_risk).unsqueeze(-1),
                        ],
                        dim=-1,
                    )
                    mismatch_feat = self.mismatch_fusion_encoder(mismatch_inputs)

        # 7. Dynamic fusion. In strict mode the observed response is available
        # to the risk head through mismatch_feat.
        parts = [outer_features, state_feat]
        if self.use_score_behavior and self.use_direct_score_fusion:
            parts.append(score_feat)
        if self.explicit_mismatch_fusion:
            parts.append(mismatch_feat)
        if self.use_visual_behavior:
            parts.append(inner_feat_for_fusion)
        fused = self.fusion(torch.cat(parts, dim=-1))

        # 8. Risk classification
        frame_risk, video_risk, ttc = self.risk_classifier(fused)

        # H8: gaze x outer-danger cross-view mismatch (optional)
        if self.use_gaze_danger:
            gi = self.gaze_indices
            gaze_4d = batch['inner_scores'][..., list(gi)]
            gaze_danger_mismatch, danger_4d = self.gaze_danger_head(
                outer_features, gaze_4d
            )

        # 9. Behavior classification (auxiliary)
        behavior_logits = self.behavior_classifier(fused)

        # 10. Contrastive features
        outer_z = F.normalize(self.outer_contrast_proj(outer_features), dim=-1)
        inner_z = F.normalize(self.inner_contrast_proj(inner_features), dim=-1)

        result = {
            'frame_risk': frame_risk,
            'video_risk': video_risk,
            'ttc': ttc,
            'outer_z': outer_z,
            'inner_z': inner_z,
            'behavior_logits': behavior_logits,
            'outer_features': outer_features,
            'inner_features': inner_features,
        }

        if self.use_score_behavior and self.use_behavior_predictor:
            result['predicted_scores'] = predicted_scores
        if (self.use_score_behavior and self.use_behavior_predictor
                and self.use_mismatch):
            result['mismatch_risk'] = mismatch_risk
            result['mismatch_magnitude'] = mismatch_mag
            result['temporal_risk'] = temporal_risk

        if self.use_gaze_danger:
            result['gaze_danger_mismatch'] = gaze_danger_mismatch
            result['danger_4d'] = danger_4d

        if self.use_visual_behavior:
            result['pred_inner_latent'] = pred_inner_latent
            result['actual_inner_latent'] = actual_inner_latent
            result['visual_mismatch_risk'] = vis_mm_risk
            result['visual_mismatch_magnitude'] = vis_mm_mag
            result['visual_temporal_risk'] = vis_temp_risk

        # ===== v3 KD heads =====
        if self.use_kd_heads:
            # Per-timestep 4-class consistency from fused [B, T, D]
            result['consis_logits'] = self.consistency_head(fused)  # [B, T, 4]
            # Per-video DLT + objtype from temporally-pooled fused
            video_feat = fused.mean(dim=1)                          # [B, D]
            result['dlt_pred'] = self.dlt_regressor(video_feat).squeeze(-1)  # [B]
            result['objtype_logits'] = self.objtype_classifier(video_feat)   # [B, 5]

        return result


class FocalLoss(nn.Module):
    """Focal Loss for extreme class imbalance (2% positive frames)."""

    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        p = torch.sigmoid(logits)
        pt = p * targets + (1 - p) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal = alpha_t * (1 - pt) ** self.gamma * bce
        return focal.mean()


class InfoNCELoss(nn.Module):
    """InfoNCE contrastive loss for cross-view alignment."""

    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, z_outer, z_inner):
        B, T, D = z_outer.shape
        z_o = z_outer.reshape(B * T, D)
        z_i = z_inner.reshape(B * T, D)
        sim = torch.mm(z_o, z_i.t()) / self.temperature
        labels = torch.arange(B * T, device=sim.device)
        loss_o2i = F.cross_entropy(sim, labels)
        loss_i2o = F.cross_entropy(sim.t(), labels)
        return (loss_o2i + loss_i2o) / 2


def compute_expectation_loss(outputs, batch, cfg):
    """Stage-1 ERV objective with no collision-risk or cross-view loss."""
    if 'predicted_scores' not in outputs:
        raise RuntimeError('expectation stage requires predicted_scores')
    response_loss = response_regression_loss(
        outputs['predicted_scores'],
        batch['inner_scores'],
        frame_labels=batch['frame_labels'],
        risk_free_only=True,
    )
    behavior = response_loss * cfg['training']['loss_behavior_weight']
    return {
        'response_loss': response_loss,
        'behavior': behavior,
        'total': behavior,
    }


def compute_risk_stage_loss(outputs, batch, cfg):
    """Stage-2 ERV objective after the expectation branch is frozen."""
    losses = compute_loss(outputs, batch, cfg)
    losses['total'] = (
        losses['risk']
        + losses['mismatch']
        + losses['temporal_mismatch']
    )
    return losses


def compute_loss(outputs, batch, cfg):
    """Compute all losses for QwenCVWM."""
    losses = {}
    training_cfg = cfg['training']
    focal = FocalLoss(alpha=0.25, gamma=2.0)

    # Risk
    losses['risk_frame'] = focal(outputs['frame_risk'], batch['frame_labels'])
    losses['risk_video'] = focal(outputs['video_risk'], batch['video_label'])
    losses['risk'] = (losses['risk_frame'] + 0.5 * losses['risk_video']) * \
                     training_cfg['loss_risk_weight']

    # Score-based behavior prediction (Smooth L1, robust to large-scale dims 36-39)
    use_score = cfg['model'].get(
        'use_score_behavior', cfg['model'].get('use_behavior_loss', True)
    )
    use_behavior_predictor = cfg['model'].get(
        'use_behavior_predictor', use_score
    )
    if use_score and use_behavior_predictor and 'predicted_scores' in outputs:
        losses['behavior'] = response_regression_loss(
            outputs['predicted_scores'],
            batch['inner_scores'],
            frame_labels=batch.get('frame_labels'),
            risk_free_only=training_cfg.get(
                'behavior_risk_free_only', False
            ),
        ) * training_cfg['loss_behavior_weight']
    else:
        losses['behavior'] = torch.tensor(0.0, device=outputs['frame_risk'].device)

    # Score-based mismatch
    use_mismatch = cfg['model'].get('use_mismatch', True)
    if (use_mismatch and use_score and use_behavior_predictor
            and 'mismatch_risk' in outputs):
        mismatch_labels = batch['frame_labels']
        losses['mismatch'] = focal(outputs['mismatch_risk'], mismatch_labels) * \
                            training_cfg['loss_mismatch_weight']
        losses['temporal_mismatch'] = focal(outputs['temporal_risk'], mismatch_labels) * \
                                     training_cfg['loss_mismatch_weight'] * 0.5
    else:
        losses['mismatch'] = torch.tensor(0.0, device=outputs['frame_risk'].device)
        losses['temporal_mismatch'] = torch.tensor(0.0, device=outputs['frame_risk'].device)

    # H8 gaze x outer-danger cross-view mismatch
    if 'gaze_danger_mismatch' in outputs:
        gd = outputs['gaze_danger_mismatch']
        frame_lbl = batch['frame_labels']
        with torch.autocast(device_type='cuda', enabled=False):
            bce = F.binary_cross_entropy(
                gd.float().clamp(1e-6, 1 - 1e-6), frame_lbl.float()
            )
        losses['gaze_danger'] = bce * training_cfg.get(
            'loss_gaze_danger_weight', 0.3
        )

        danger_4d = outputs['danger_4d']
        mask = (frame_lbl > 0.5).float()
        if mask.sum() > 0:
            ent = -(danger_4d * (danger_4d + 1e-6).log()).sum(-1)
            losses['gaze_danger_aux'] = (
                (ent * mask).sum() / mask.sum()
                * training_cfg.get('loss_gaze_danger_aux_weight', 0.1)
            )
        else:
            losses['gaze_danger_aux'] = torch.tensor(
                0.0, device=outputs['frame_risk'].device
            )
    else:
        losses['gaze_danger'] = torch.tensor(
            0.0, device=outputs['frame_risk'].device
        )
        losses['gaze_danger_aux'] = torch.tensor(
            0.0, device=outputs['frame_risk'].device
        )

    # Visual behavior prediction (latent-space, image-based)
    if cfg['model'].get('use_visual_behavior', False) and 'pred_inner_latent' in outputs:
        losses['visual_behavior'] = F.mse_loss(
            outputs['pred_inner_latent'],
            outputs['actual_inner_latent'].detach(),
        ) * training_cfg.get('loss_visual_behavior_weight', 0.5)

        mismatch_labels = batch['frame_labels']
        losses['visual_mismatch'] = focal(
            outputs['visual_mismatch_risk'], mismatch_labels
        ) * training_cfg.get('loss_visual_mismatch_weight', 0.3)
        losses['visual_temporal'] = focal(
            outputs['visual_temporal_risk'], mismatch_labels
        ) * training_cfg.get('loss_visual_mismatch_weight', 0.3) * 0.5
    else:
        losses['visual_behavior'] = torch.tensor(0.0, device=outputs['frame_risk'].device)
        losses['visual_mismatch'] = torch.tensor(0.0, device=outputs['frame_risk'].device)
        losses['visual_temporal'] = torch.tensor(0.0, device=outputs['frame_risk'].device)

    # Contrastive
    infonce = InfoNCELoss(temperature=0.07)
    losses['contrastive'] = infonce(outputs['outer_z'], outputs['inner_z']) * \
                           training_cfg['loss_contrastive_weight']

    # Behavior classification (auxiliary from fatigue/distract annotations)
    if 'behavior_logits' in outputs and 'behavior_labels' in batch:
        beh_logits = outputs['behavior_logits']  # [B, T, num_classes]
        beh_labels = batch['behavior_labels']     # [B, T] long
        B, T, C = beh_logits.shape
        losses['behavior_cls'] = F.cross_entropy(
            beh_logits.reshape(B * T, C), beh_labels.reshape(B * T),
            label_smoothing=0.1,
        ) * training_cfg.get('loss_behavior_cls_weight', 0.3)
    else:
        losses['behavior_cls'] = torch.tensor(0.0, device=outputs['frame_risk'].device)

    # ===== v3 KD losses (supervised by Qwen3.6-27B teacher GT) =====
    # Each KD loss is masked by qwen_valid (per-sample 0/1) so that videos
    # without teacher GT contribute zero gradient to KD heads.
    use_kd = cfg['model'].get('use_kd_heads', False)
    device = outputs['frame_risk'].device
    if use_kd and 'consis_logits' in outputs and 'qwen_consis_label' in batch:
        consis_logits = outputs['consis_logits']                  # [B, T, 4]
        consis_label = batch['qwen_consis_label']                  # [B, T] long, -1 = ignore
        qwen_valid = batch.get('qwen_valid',
                               torch.ones(consis_label.shape[0], device=device))  # [B]
        B, T, C = consis_logits.shape
        # CE with ignore_index=-1 already drops hallucination-filtered frames;
        # multiply by per-sample valid mask broadcast over T to drop folders without GT.
        per_frame = F.cross_entropy(
            consis_logits.reshape(B * T, C),
            consis_label.reshape(B * T),
            ignore_index=-1, reduction='none',
        ).reshape(B, T)
        valid_mask = qwen_valid.unsqueeze(-1).expand_as(per_frame).float()
        denom = valid_mask.sum().clamp(min=1.0)
        losses['kd_consis'] = (per_frame * valid_mask).sum() / denom * \
                              training_cfg.get('loss_kd_consis_weight', 0.3)
    else:
        losses['kd_consis'] = torch.tensor(0.0, device=device)

    if use_kd and 'dlt_pred' in outputs and 'qwen_dlt' in batch:
        qwen_valid = batch.get('qwen_valid',
                               torch.ones(outputs['dlt_pred'].shape[0], device=device))
        per_video = F.smooth_l1_loss(
            outputs['dlt_pred'], batch['qwen_dlt'], reduction='none'
        )
        denom = qwen_valid.sum().clamp(min=1.0)
        losses['kd_dlt'] = (per_video * qwen_valid).sum() / denom * \
                           training_cfg.get('loss_kd_dlt_weight', 0.5)
    else:
        losses['kd_dlt'] = torch.tensor(0.0, device=device)

    if use_kd and 'objtype_logits' in outputs and 'qwen_objtype' in batch:
        qwen_valid = batch.get('qwen_valid',
                               torch.ones(outputs['objtype_logits'].shape[0], device=device))
        per_video = F.cross_entropy(
            outputs['objtype_logits'], batch['qwen_objtype'],
            ignore_index=-1, reduction='none', label_smoothing=0.1,
        )
        denom = qwen_valid.sum().clamp(min=1.0)
        losses['kd_obj'] = (per_video * qwen_valid).sum() / denom * \
                           training_cfg.get('loss_kd_obj_weight', 0.2)
    else:
        losses['kd_obj'] = torch.tensor(0.0, device=device)

    losses['total'] = losses['risk'] + losses['behavior'] + \
                     losses['mismatch'] + losses['temporal_mismatch'] + \
                     losses['contrastive'] + losses['behavior_cls'] + \
                     losses['visual_behavior'] + losses['visual_mismatch'] + \
                     losses['visual_temporal'] + \
                     losses['gaze_danger'] + losses['gaze_danger_aux'] + \
                     losses['kd_consis'] + losses['kd_dlt'] + losses['kd_obj']
    return losses
