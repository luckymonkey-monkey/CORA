"""
CVWM Unified Training Script

Supports all model types, baselines, ablations, and distillation experiments
through a single entry point with config-driven experiment selection.

Usage:
    # Our models
    python train_unified.py --experiment cvwm_v2
    python train_unified.py --experiment qwen_cvwm

    # Baselines
    python train_unified.py --experiment baseline_3dcnn
    python train_unified.py --experiment baseline_lstm_cnn
    python train_unified.py --experiment baseline_vit_temporal
    python train_unified.py --experiment baseline_outer_strong
    python train_unified.py --experiment baseline_inner_strong
    python train_unified.py --experiment baseline_late_fusion

    # Ablations
    python train_unified.py --experiment ablation_no_cross_attn
    python train_unified.py --experiment ablation_no_temporal
    ...

    # Distillation
    python train_unified.py --experiment distill_qwen_to_v2 --teacher_ckpt <path>

    # Run ALL experiments sequentially
    python train_unified.py --run_all

    # DeepSpeed (for Qwen)
    deepspeed --num_gpus=4 train_unified.py --experiment qwen_cvwm
"""

import argparse
import copy
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler
from torch.amp import autocast
from torch.nn.parallel import DataParallel
import yaml

from data import build_dataloaders
from models import build_model
from models.baselines import build_baseline
from models.distillation import DistillationWrapper, DistillationLoss, EnsembleTeacher
from models.cvwm import compute_loss as compute_loss_v2
from utils.metrics import (
    compute_metrics, compute_decision_lead_time, find_optimal_threshold,
    compute_ttc_metrics, compute_classification_f1, compute_forecast_metrics,
    compute_state_forecast_metrics,
)


def parse_args():
    parser = argparse.ArgumentParser(description='CVWM Unified Training')
    parser.add_argument('--experiment', type=str, default='cvwm_v2',
                        help='Experiment name from configs/experiments.yaml')
    parser.add_argument('--config', type=str, default='configs/experiments.yaml',
                        help='Path to experiments config')
    parser.add_argument('--run_all', action='store_true',
                        help='Run ALL experiments sequentially')
    parser.add_argument('--run_baselines', action='store_true',
                        help='Run all baseline experiments')
    parser.add_argument('--run_ablations', action='store_true',
                        help='Run all ablation experiments')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--init-checkpoint', type=str, default=None,
                        help='Warm-start matching model weights without resuming epoch state')
    parser.add_argument('--teacher_ckpt', type=str, default=None,
                        help='Teacher checkpoint for distillation')
    parser.add_argument('--gpus', type=str, default='0,1,2,3')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--data_root', type=str, default=None,
                        help='Override cfg[data][root] (workaround for stale NFS)')
    parser.add_argument('--output_suffix', type=str, default=None,
                        help='Append suffix to output dir to keep concurrent runs separate')
    parser.add_argument('--epochs', type=int, default=None, help='Override training epochs')
    parser.add_argument('--batch_size', type=int, default=None, help='Override batch size')
    parser.add_argument('--num_workers', type=int, default=None, help='Override dataloader workers')
    parser.add_argument('--max_train_batches', type=int, default=None, help='Limit train batches for smoke tests')
    parser.add_argument('--max_eval_batches', type=int, default=None, help='Limit eval batches for smoke tests')
    parser.add_argument(
        '--mismatch-adapter-only', action='store_true',
        help='Freeze the warm-started base and train only predictor/mismatch adapter modules',
    )
    # DeepSpeed
    parser.add_argument('--local_rank', type=int, default=-1)
    parser.add_argument('--deepspeed', type=str, default=None)
    return parser.parse_args()


def load_experiment_config(args):
    """Load and merge experiment config with shared settings."""
    with open(args.config) as f:
        all_cfg = yaml.safe_load(f)

    shared = all_cfg['shared']
    exp_cfg = all_cfg['experiments'][args.experiment]

    # Merge: experiment overrides shared
    cfg = copy.deepcopy(shared)
    for key, value in exp_cfg.items():
        if key == 'description':
            cfg['description'] = value
        elif isinstance(value, dict) and key in cfg:
            cfg[key].update(value)
        else:
            cfg[key] = value

    # Ensure training config exists
    if 'training' not in cfg:
        cfg['training'] = {}

    return cfg


def build_experiment_model(cfg, device, teacher_ckpt=None):
    """Build model based on experiment type."""
    model_type = cfg['model']['type']

    if model_type == 'cvwm_v2':
        # Use the original v2 model
        v2_cfg = {
            'model': cfg['model'],
            'data': cfg['data'],
            'training': cfg['training'],
        }
        model = build_model(v2_cfg)

    elif model_type == 'qwen_vlm':
        from models.qwen_cvwm import QwenCVWM
        model = QwenCVWM({'model': cfg['model'], 'data': cfg['data'], 'training': cfg['training']})

    elif model_type.startswith('baseline_'):
        model = build_baseline(cfg)

    elif model_type == 'distillation':
        # Build teacher
        teacher_cfg = copy.deepcopy(cfg)
        teacher_cfg['model'] = cfg['model']['teacher']
        teacher = build_experiment_model(teacher_cfg, device)

        if teacher_ckpt:
            ckpt = torch.load(teacher_ckpt, map_location=device, weights_only=False)
            teacher.load_state_dict(ckpt.get('model', ckpt))
            print(f"Loaded teacher from {teacher_ckpt}")

        # Build student
        student_cfg = copy.deepcopy(cfg)
        student_cfg['model'] = cfg['model']['student']
        student = build_experiment_model(student_cfg, device)

        model = DistillationWrapper(teacher, student, cfg)

    elif model_type == 'ensemble':
        # Load multiple checkpoints
        checkpoints = cfg['model'].get('checkpoints', [])
        base_cfg = copy.deepcopy(cfg)
        base_cfg['model'] = {'type': cfg['model']['model_type'], 'name': 'cvwm'}
        base_cfg['model'].update(cfg.get('model', {}))

        models = []
        for ckpt_path in checkpoints:
            m = build_model(base_cfg)
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            m.load_state_dict(ckpt.get('model', ckpt))
            models.append(m)

        model = EnsembleTeacher(models, method=cfg['model'].get('ensemble_method', 'mean'))

    else:
        raise ValueError(f"Unknown model type: {model_type}")

    return model


def get_loss_fn(cfg):
    """Get appropriate loss function based on model type."""
    model_type = cfg['model']['type']

    if model_type == 'distillation':
        distill_cfg = cfg['model']['distill']
        return DistillationLoss(
            temperature=distill_cfg['temperature'],
            alpha_hard=distill_cfg['alpha_hard'],
            alpha_soft=distill_cfg['alpha_soft'],
            alpha_feature=distill_cfg['alpha_feature'],
        )
    else:
        # Standard focal loss for all models
        from models.qwen_cvwm import FocalLoss
        return None  # Use compute_loss functions directly


def _binary_focal_loss(logits, targets, alpha=0.25, gamma=2.0):
    """Local focal loss to keep baseline training independent of VLM/PEFT deps."""
    targets = targets.float()
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    probs = torch.sigmoid(logits)
    p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    return (alpha_t * (1.0 - p_t).pow(gamma) * bce).mean()


def compute_baseline_loss(outputs, batch, cfg):
    """Compute loss for baseline models (frame + video risk only)."""
    losses = {}
    losses['risk_frame'] = _binary_focal_loss(outputs['frame_risk'], batch['frame_labels'])
    losses['risk_video'] = _binary_focal_loss(outputs['video_risk'], batch['video_label'])
    losses['total'] = losses['risk_frame'] + 0.5 * losses['risk_video']
    if 'rollout_prediction' in outputs and 'rollout_target' in outputs:
        rollout = torch.nn.functional.smooth_l1_loss(
            outputs['rollout_prediction'], outputs['rollout_target']
        )
        losses['rollout_latent'] = rollout
        losses['total'] = losses['total'] + (
            cfg.get('training', {}).get('loss_latent_weight', 1.0) * rollout
        )
    if 'predicted_scores' in outputs and cfg.get('training', {}).get('loss_behavior_weight', 0.0) > 0:
        behavior = torch.nn.functional.smooth_l1_loss(
            outputs['predicted_scores'], batch['inner_scores'].detach()
        )
        losses['behavior'] = behavior
        losses['total'] = losses['total'] + cfg['training']['loss_behavior_weight'] * behavior
    return losses


def train_one_epoch(model, loader, optimizer, scaler, cfg, epoch, device, is_distill=False):
    """Train one epoch."""
    model.train()
    total_loss = 0.0
    loss_components = {}
    n_batches = 0

    max_train_batches = cfg['training'].get('max_train_batches')

    for batch_idx, batch in enumerate(loader):
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}

        optimizer.zero_grad()

        with autocast('cuda', enabled=cfg['training'].get('mixed_precision', True)):
            outputs = model(batch)

            if is_distill:
                loss_fn = DistillationLoss(
                    temperature=cfg['model']['distill']['temperature'],
                    alpha_hard=cfg['model']['distill']['alpha_hard'],
                    alpha_soft=cfg['model']['distill']['alpha_soft'],
                    alpha_feature=cfg['model']['distill']['alpha_feature'],
                )
                losses = loss_fn(
                    outputs, batch,
                    hard_loss_fn=lambda o, b: compute_baseline_loss(o, b, cfg),
                    feature_projectors=model.feature_projectors if hasattr(model, 'feature_projectors') else None,
                    feature_layers=cfg['model']['distill'].get('feature_layers', []),
                )
            elif cfg['model']['type'] == 'cvwm_v2':
                losses = compute_loss_v2(outputs, batch, cfg, model=model)
            else:
                losses = compute_baseline_loss(outputs, batch, cfg)

        scaler.scale(losses['total']).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), cfg['training'].get('gradient_clip', 1.0))
        scaler.step(optimizer)
        scaler.update()

        total_loss += losses['total'].item()
        for k, v in losses.items():
            if k != 'total' and isinstance(v, torch.Tensor):
                loss_components[k] = loss_components.get(k, 0.0) + v.item()
        n_batches += 1

        if batch_idx % cfg['logging']['log_interval'] == 0:
            avg = total_loss / n_batches
            comp_str = " | ".join(f"{k}={v/n_batches:.4f}" for k, v in sorted(loss_components.items()))
            print(f"  [{batch_idx}/{len(loader)}] loss={avg:.4f}  {comp_str}")

        if max_train_batches is not None and n_batches >= max_train_batches:
            print(f"  [smoke] reached max_train_batches={max_train_batches}")
            break

    avg_loss = total_loss / max(n_batches, 1)
    avg_components = {k: v / max(n_batches, 1) for k, v in loss_components.items()}
    return avg_loss, avg_components


@torch.no_grad()
def evaluate(model, loader, cfg, device, is_distill=False):
    """Evaluate model with extended metrics for cvwm_v2."""
    model.eval()
    total_loss = 0.0
    n_batches = 0

    all_frame_preds = []
    all_frame_labels = []
    all_video_preds = []
    all_video_labels = []

    is_extended = cfg['model']['type'] == 'cvwm_v2'
    all_ttc_preds = []
    all_ttc_targets = []
    all_ttc_masks = []
    all_ctype_preds = []
    all_ctype_labels = []
    all_forecast_preds = []
    all_forecast_labels = []
    all_state_preds = []
    all_state_targets = []
    all_state_masks = []
    per_video_frame_preds = []
    per_video_frame_labels = []

    max_eval_batches = cfg.get('eval', {}).get('max_eval_batches')

    for batch_idx, batch in enumerate(loader):
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}

        with autocast('cuda', enabled=cfg['training'].get('mixed_precision', True)):
            outputs = model(batch)

            if is_distill:
                student_out = outputs['student']
                losses = compute_baseline_loss(student_out, batch, cfg)
            elif is_extended:
                student_out = outputs
                losses = compute_loss_v2(outputs, batch, cfg, model=model)
            else:
                student_out = outputs
                losses = compute_baseline_loss(outputs, batch, cfg)

        total_loss += losses['total'].item()
        n_batches += 1

        frame_probs = torch.sigmoid(student_out['frame_risk']).cpu().numpy()
        frame_labels = batch['frame_labels'].cpu().numpy()
        video_probs = torch.sigmoid(student_out['video_risk']).cpu().numpy()
        video_labels = batch['video_label'].cpu().numpy()

        all_frame_preds.extend(frame_probs.flatten())
        all_frame_labels.extend(frame_labels.flatten())
        all_video_preds.extend(video_probs.flatten())
        all_video_labels.extend(video_labels.flatten())

        for b in range(frame_probs.shape[0]):
            per_video_frame_preds.append(frame_probs[b])
            per_video_frame_labels.append(frame_labels[b])

        if max_eval_batches is not None and n_batches >= max_eval_batches:
            print(f"  [smoke-eval] reached max_eval_batches={max_eval_batches}")
            break

        if is_extended:
            if 'ttc' in student_out:
                all_ttc_preds.extend(student_out['ttc'].cpu().numpy().flatten())
                all_ttc_targets.extend(batch['ttc_target'][:, -1].cpu().numpy().flatten())
                all_ttc_masks.extend(batch['ttc_mask'][:, -1].cpu().numpy().flatten())

            if 'collision_type_logits' in student_out:
                ct_pred = student_out['collision_type_logits'].argmax(dim=-1).cpu().numpy()
                all_ctype_preds.extend(ct_pred.flatten())
                all_ctype_labels.extend(batch['collision_type'].cpu().numpy().flatten())

            if 'future_risks' in student_out:
                fr = torch.sigmoid(student_out['future_risks']).cpu().numpy()
                fl = batch['frame_labels'].cpu().numpy()
                B, T, K = fr.shape
                for b in range(B):
                    for t in range(T):
                        horizon_labels = []
                        for k in range(K):
                            future_t = t + k + 1
                            if future_t < T:
                                horizon_labels.append(fl[b, future_t])
                            else:
                                horizon_labels.append(fl[b, -1])
                        all_forecast_preds.append(fr[b, t])
                        all_forecast_labels.append(np.array(horizon_labels))

            if 'predicted_state' in student_out:
                ps = student_out['predicted_state'][:, :-1].cpu().numpy()
                gt = batch['states'][:, 1:].cpu().numpy()
                sm = batch['state_masks'][:, 1:].cpu().numpy()
                all_state_preds.append(ps)
                all_state_targets.append(gt)
                all_state_masks.append(sm)

    avg_loss = total_loss / max(n_batches, 1)
    frame_metrics = compute_metrics(all_frame_preds, all_frame_labels)
    video_metrics = compute_metrics(all_video_preds, all_video_labels)

    opt_thresh, opt_f1 = find_optimal_threshold(
        np.array(all_frame_preds), np.array(all_frame_labels)
    )

    dlt = compute_decision_lead_time(
        per_video_frame_preds, per_video_frame_labels,
        fps=cfg.get('eval', {}).get('fps', 5.0), threshold=opt_thresh,
    )

    result = {
        'loss': avg_loss,
        'frame': frame_metrics,
        'video': video_metrics,
        'optimal_threshold': opt_thresh,
        'optimal_f1': opt_f1,
        'dlt': dlt,
    }

    if is_extended:
        if all_ttc_preds:
            result['ttc'] = compute_ttc_metrics(all_ttc_preds, all_ttc_targets, all_ttc_masks)
        if all_ctype_preds:
            result['collision_type_f1'] = compute_classification_f1(
                all_ctype_preds, all_ctype_labels, num_classes=6
            )
        if all_forecast_preds:
            fp = np.array(all_forecast_preds)
            fl = np.array(all_forecast_labels)
            result['forecast'] = compute_forecast_metrics(fp, fl, n_horizons=fp.shape[1])
        if all_state_preds:
            sp = np.concatenate(all_state_preds, axis=0)
            st = np.concatenate(all_state_targets, axis=0)
            sm = np.concatenate(all_state_masks, axis=0)
            result['vehicle_state'] = compute_state_forecast_metrics(sp, st, sm)

    return result


def run_experiment(args, experiment_name):
    """Run a single experiment."""
    args.experiment = experiment_name
    cfg = load_experiment_config(args)

    if getattr(args, 'data_root', None):
        cfg['data']['root'] = args.data_root
        print(f"[data_root override] -> {args.data_root}")
    if getattr(args, 'epochs', None) is not None:
        cfg['training']['epochs'] = args.epochs
        print(f"[epochs override] -> {args.epochs}")
    if getattr(args, 'batch_size', None) is not None:
        cfg['training']['batch_size'] = args.batch_size
        print(f"[batch_size override] -> {args.batch_size}")
    if getattr(args, 'num_workers', None) is not None:
        cfg['data']['num_workers'] = args.num_workers
        print(f"[num_workers override] -> {args.num_workers}")
    if getattr(args, 'max_train_batches', None) is not None:
        cfg.setdefault('training', {})['max_train_batches'] = args.max_train_batches
        print(f"[max_train_batches override] -> {args.max_train_batches}")
    if getattr(args, 'max_eval_batches', None) is not None:
        cfg.setdefault('eval', {})['max_eval_batches'] = args.max_eval_batches
        print(f"[max_eval_batches override] -> {args.max_eval_batches}")
    if getattr(args, 'mismatch_adapter_only', False):
        cfg.setdefault('training', {})['mismatch_adapter_only'] = True
        print('[mismatch_adapter_only override] -> true')

    print(f"\n{'='*70}")
    print(f"Experiment: {experiment_name}")
    print(f"Description: {cfg.get('description', 'N/A')}")
    print(f"{'='*70}\n")

    # Setup
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpus
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    n_gpus = torch.cuda.device_count()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Output directory
    out_name = experiment_name + (f"_{args.output_suffix}" if getattr(args, 'output_suffix', None) else '')
    save_dir = Path(cfg['logging']['output_base']) / out_name
    save_dir.mkdir(parents=True, exist_ok=True)

    with open(save_dir / 'config.yaml', 'w') as f:
        yaml.dump(cfg, f)

    # Data
    print("Building dataloaders...")
    loaders, datasets = build_dataloaders(cfg)
    print(f"Train: {len(datasets['train'])}, Val: {len(datasets['val'])}, Test: {len(datasets['test'])}")

    # Model
    print(f"Building model: {cfg['model']['type']}")
    is_distill = cfg['model']['type'] == 'distillation'
    model = build_experiment_model(cfg, device, teacher_ckpt=args.teacher_ckpt)

    if args.init_checkpoint:
        init_payload = torch.load(
            args.init_checkpoint, map_location='cpu', weights_only=False
        )
        init_state = init_payload.get('model', init_payload)
        if init_state and next(iter(init_state)).startswith('module.'):
            init_state = {
                key.removeprefix('module.'): value
                for key, value in init_state.items()
            }
        missing, unexpected = model.load_state_dict(init_state, strict=False)
        print(
            f"Warm-started from {args.init_checkpoint}: "
            f"missing={len(missing)}, unexpected={len(unexpected)}"
        )

    if cfg['training'].get('mismatch_adapter_only', False):
        trainable_prefixes = (
            'behavior_predictor.',
            'mismatch_detector.',
            'mismatch_risk_fusion.',
        )
        for name, parameter in model.named_parameters():
            parameter.requires_grad = name.startswith(trainable_prefixes)
        trainable_names = [
            name for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ]
        if not trainable_names:
            raise RuntimeError('mismatch_adapter_only selected no trainable parameters')
        print(
            'Adapter-only trainable tensors: '
            f"{len(trainable_names)} ({', '.join(trainable_prefixes)})"
        )

    if n_gpus > 1 and not is_distill:
        model = DataParallel(model)
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {total_params:,} total, {trainable_params:,} trainable")

    # Optimizer with discriminative learning rates
    base_lr = cfg['training']['lr']
    raw = model.module if hasattr(model, 'module') else model

    if cfg['model']['type'] == 'cvwm_v2' and hasattr(raw, 'outer_encoder'):
        encoder_params = []
        other_params = []
        uncertainty_params = []
        for name, param in raw.named_parameters():
            if not param.requires_grad:
                continue
            if 'encoder' in name and 'score_encoder' not in name:
                encoder_params.append(param)
            elif 'uncertainty_weighter' in name:
                uncertainty_params.append(param)
            else:
                other_params.append(param)

        param_groups = [
            {'params': encoder_params, 'lr': base_lr * 0.1, 'name': 'encoder'},
            {'params': other_params, 'lr': base_lr, 'name': 'other'},
            {'params': uncertainty_params, 'lr': base_lr * 2.0, 'name': 'uncertainty'},
        ]
        optimizer = torch.optim.AdamW(
            [g for g in param_groups if len(g['params']) > 0],
            lr=base_lr,
            weight_decay=cfg['training'].get('weight_decay', 0.05),
        )
    else:
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=base_lr,
            weight_decay=cfg['training'].get('weight_decay', 0.05),
        )

    # Scheduler
    warmup = cfg['training'].get('warmup_epochs', 3)
    total_epochs = cfg['training']['epochs']
    min_lr = cfg['training'].get('min_lr', 1e-6)
    base_lr = cfg['training']['lr']

    def lr_lambda(epoch):
        if epoch < warmup:
            return (epoch + 1) / warmup
        progress = (epoch - warmup) / max(total_epochs - warmup, 1)
        return max(min_lr / base_lr, 0.5 * (1.0 + np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = GradScaler('cuda', enabled=cfg['training'].get('mixed_precision', True))

    # Resume
    start_epoch = 0
    best_auc = 0.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        raw = model.module if hasattr(model, 'module') else model
        raw.load_state_dict(ckpt['model'])
        start_epoch = ckpt.get('epoch', 0) + 1
        best_auc = ckpt.get('best_auc', 0.0)
        print(f"Resumed from epoch {start_epoch}")

    # Training loop
    results_history = []
    epochs_without_improvement = 0

    if cfg['training'].get('mismatch_adapter_only', False) and args.init_checkpoint:
        print('\nEpoch 0 validation (zero residual adapter)')
        initial_val = evaluate(model, loaders['val'], cfg, device, is_distill)
        best_auc = initial_val['frame']['auc']
        results_history.append({
            'epoch': 0,
            'train_loss': None,
            'val_loss': initial_val['loss'],
            'frame_auc': initial_val['frame']['auc'],
            'frame_ap': initial_val['frame']['ap'],
            'video_auc': initial_val['video']['auc'],
        })
        raw = model.module if hasattr(model, 'module') else model
        torch.save({
            'epoch': -1,
            'model': raw.state_dict(),
            'best_auc': best_auc,
            'val_results': initial_val,
            'config': cfg,
        }, save_dir / 'best_model.pth')
        print(
            f"  Initial Val - AUC: {initial_val['frame']['auc']:.4f}, "
            f"AP: {initial_val['frame']['ap']:.4f}"
        )

    for epoch in range(start_epoch, total_epochs):
        print(f"\nEpoch {epoch + 1}/{total_epochs}")

        # Unfreeze encoder at specified epoch with reduced lr
        unfreeze_epoch = cfg['model'].get('unfreeze_epoch', -1)
        if epoch == unfreeze_epoch:
            raw_model = model.module if hasattr(model, 'module') else model
            if hasattr(raw_model, 'unfreeze_encoders'):
                raw_model.unfreeze_encoders()
                trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
                print(f"  *** Unfroze encoders at epoch {epoch+1}! Trainable params: {trainable:,}")

                # Rebuild optimizer with encoder at 0.1x lr
                encoder_params = []
                other_params = []
                uncertainty_params = []
                for name, param in raw_model.named_parameters():
                    if not param.requires_grad:
                        continue
                    if 'encoder' in name and 'score_encoder' not in name:
                        encoder_params.append(param)
                    elif 'uncertainty_weighter' in name:
                        uncertainty_params.append(param)
                    else:
                        other_params.append(param)

                encoder_lr = base_lr * 0.1
                param_groups = [
                    {'params': encoder_params, 'lr': encoder_lr, 'name': 'encoder'},
                    {'params': other_params, 'lr': base_lr, 'name': 'other'},
                    {'params': uncertainty_params, 'lr': base_lr * 2.0, 'name': 'uncertainty'},
                ]
                optimizer = torch.optim.AdamW(
                    [g for g in param_groups if len(g['params']) > 0],
                    lr=base_lr,
                    weight_decay=cfg['training'].get('weight_decay', 0.05),
                )
                scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
                for _ in range(epoch + 1):
                    scheduler.step()
                print(f"  *** Rebuilt optimizer: encoder lr={encoder_lr:.2e}, heads lr={base_lr:.2e}")

        train_loss, train_comp = train_one_epoch(
            model, loaders['train'], optimizer, scaler, cfg, epoch, device, is_distill
        )
        scheduler.step()
        print(f"  Train Loss: {train_loss:.4f}")
        if train_comp:
            comp_str = ", ".join(f"{k}={v:.4f}" for k, v in sorted(train_comp.items()))
            print(f"  Components: {comp_str}")

        # Validate
        val_results = evaluate(model, loaders['val'], cfg, device, is_distill)
        print(f"  Val - Loss: {val_results['loss']:.4f}, "
              f"Frame AUC: {val_results['frame']['auc']:.4f}, "
              f"AP: {val_results['frame']['ap']:.4f}, "
              f"Video AUC: {val_results['video']['auc']:.4f}")
        if 'dlt' in val_results:
            dlt = val_results['dlt']
            print(f"  DLT: mean={dlt['dlt_mean']:.2f}s, detected={dlt['dlt_detected_ratio']:.2%}")
        if 'ttc' in val_results:
            ttc = val_results['ttc']
            print(f"  TTC: MAE={ttc['ttc_mae']:.3f}, RMSE={ttc['ttc_rmse']:.3f}, Acc@1s={ttc['ttc_acc_1s']:.3f}")
        if 'collision_type_f1' in val_results:
            print(f"  Collision Type F1: {val_results['collision_type_f1']:.4f}")
        if 'forecast' in val_results:
            fc = val_results['forecast']
            print(f"  Forecast AUC avg: {fc['forecast_auc_avg']:.4f}")

        epoch_record = {
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'val_loss': val_results['loss'],
            'frame_auc': val_results['frame']['auc'],
            'frame_ap': val_results['frame']['ap'],
            'video_auc': val_results['video']['auc'],
        }
        if 'ttc' in val_results:
            epoch_record['ttc_mae'] = val_results['ttc']['ttc_mae']
        if 'forecast' in val_results:
            epoch_record['forecast_auc_avg'] = val_results['forecast']['forecast_auc_avg']
        results_history.append(epoch_record)

        # Save best
        is_best = (
            not (save_dir / 'best_model.pth').exists()
            or val_results['frame']['auc'] > best_auc
        )
        if is_best:
            best_auc = val_results['frame']['auc']
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        raw = model.module if hasattr(model, 'module') else model
        ckpt_payload = {
            'epoch': epoch,
            'model': raw.state_dict(),
            'best_auc': best_auc,
            'val_results': val_results,
            'config': cfg,
        }
        if is_best:
            torch.save(ckpt_payload, save_dir / 'best_model.pth')
            print(f"  *** New best! AUC={best_auc:.4f}")
        # Per-epoch ckpt for compute-matched ablations (B6d). Honors
        # cfg['logging']['save_interval'] (default = save every epoch).
        save_interval = cfg.get('logging', {}).get('save_interval', 0) or 0
        if save_interval and (epoch + 1) % save_interval == 0:
            torch.save(ckpt_payload,
                       save_dir / f'checkpoint_epoch{epoch+1}.pth')

        early_stop_patience = cfg['training'].get('early_stop_patience')
        if (
            early_stop_patience is not None
            and epochs_without_improvement >= int(early_stop_patience)
        ):
            print(
                '  *** Early stopping: validation AUC did not improve for '
                f'{epochs_without_improvement} epoch(s).'
            )
            break

    # Final test
    print(f"\nFinal Test Evaluation")
    best_ckpt = torch.load(save_dir / 'best_model.pth', map_location=device, weights_only=False)
    raw = model.module if hasattr(model, 'module') else model
    raw.load_state_dict(best_ckpt['model'])

    test_results = evaluate(model, loaders['test'], cfg, device, is_distill)
    print(f"  Test - Loss: {test_results['loss']:.4f}, "
          f"Frame AUC: {test_results['frame']['auc']:.4f}, "
          f"AP: {test_results['frame']['ap']:.4f}, "
          f"F1: {test_results['frame']['f1']:.4f}, "
          f"Video AUC: {test_results['video']['auc']:.4f}")
    if 'dlt' in test_results:
        dlt = test_results['dlt']
        print(f"  DLT: mean={dlt['dlt_mean']:.2f}s, median={dlt['dlt_median']:.2f}s, "
              f"detected={dlt['dlt_detected_ratio']:.2%}, max={dlt['dlt_max']:.2f}s")
    if 'ttc' in test_results:
        ttc = test_results['ttc']
        print(f"  TTC: MAE={ttc['ttc_mae']:.3f}s, RMSE={ttc['ttc_rmse']:.3f}s, "
              f"Acc@1s={ttc['ttc_acc_1s']:.1%}")
    if 'collision_type_f1' in test_results:
        print(f"  Collision Type F1: {test_results['collision_type_f1']:.4f}")
    if 'forecast' in test_results:
        fc = test_results['forecast']
        horizon_str = ", ".join(f"h{k+1}={fc.get(f'forecast_auc_h{k+1}', 0):.3f}"
                                for k in range(5))
        print(f"  Forecast AUC: {horizon_str}, avg={fc['forecast_auc_avg']:.4f}")
    if 'vehicle_state' in test_results:
        print(f"  Vehicle State MAE: {test_results['vehicle_state']['state_mae']:.4f}")

    # Save results
    final = {
        'experiment': experiment_name,
        'description': cfg.get('description', ''),
        'test_results': test_results,
        'best_val_auc': best_auc,
        'history': results_history,
        'params': {'total': total_params, 'trainable': trainable_params},
    }
    with open(save_dir / 'final_results.json', 'w') as f:
        json.dump(final, f, indent=2, default=str)

    print(f"Results saved to {save_dir}")
    return final


def main():
    args = parse_args()

    if args.run_all:
        experiments = [
            'cvwm_v2', 'baseline_3dcnn', 'baseline_lstm_cnn',
            'baseline_vit_temporal', 'baseline_outer_strong',
            'baseline_inner_strong', 'baseline_late_fusion',
            'ablation_no_cross_attn', 'ablation_no_temporal',
            'ablation_no_state', 'ablation_no_behavior',
            'ablation_no_mismatch', 'ablation_no_contrastive',
        ]
    elif args.run_baselines:
        experiments = [
            'baseline_3dcnn', 'baseline_lstm_cnn',
            'baseline_vit_temporal', 'baseline_outer_strong',
            'baseline_inner_strong', 'baseline_late_fusion',
        ]
    elif args.run_ablations:
        experiments = [
            'ablation_no_cross_attn', 'ablation_no_temporal',
            'ablation_no_state', 'ablation_no_behavior',
            'ablation_no_mismatch', 'ablation_no_contrastive',
        ]
    else:
        experiments = [args.experiment]

    all_results = {}
    for exp_name in experiments:
        try:
            result = run_experiment(args, exp_name)
            all_results[exp_name] = result
        except Exception as e:
            print(f"\n!!! Experiment {exp_name} FAILED: {e}")
            traceback.print_exc()
            all_results[exp_name] = {'error': str(e)}

    # Summary table
    if len(experiments) > 1:
        print(f"\n{'='*90}")
        print("EXPERIMENT SUMMARY")
        print(f"{'='*90}")
        print(f"{'Experiment':<30} {'Params':>10} {'Frame AUC':>10} {'Frame AP':>10} {'Video AUC':>10}")
        print(f"{'-'*90}")
        for name, res in all_results.items():
            if 'error' in res:
                print(f"{name:<30} {'FAILED':>10}")
            else:
                params = res['params']['trainable']
                test = res['test_results']
                print(f"{name:<30} {params:>10,} "
                      f"{test['frame']['auc']:>10.4f} "
                      f"{test['frame']['ap']:>10.4f} "
                      f"{test['video']['auc']:>10.4f}")

        # Save summary
        summary_path = Path(cfg['logging']['output_base']) / 'experiment_summary.json'
        with open(summary_path, 'w') as f:
            json.dump(all_results, f, indent=2, default=str)
        print(f"\nSummary saved to {summary_path}")


if __name__ == '__main__':
    main()
