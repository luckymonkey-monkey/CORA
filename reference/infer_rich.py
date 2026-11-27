"""
Rich Inference: Structured Labels + VLM Text Description

Outputs per-frame:
  - 车外风险 (risk level, factors, object position)
  - 车内风险 (gaze, eye, phone, fatigue, behavior class)
  - 内外关联分析 (cross-view mismatch)
  - VLM场景描述 (natural language from backbone generate())

Usage:
    python infer_rich.py --gpu 0 --n_samples 5
"""

import argparse
import json
import os
import shutil
from pathlib import Path
from functools import partial

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from transformers import AutoProcessor

from data.qwen_dataset import QwenCVWMDataset, collate_fn
from data.dataset import (
    split_folders, INNER_SCORE_KEYS, INNER_SCORE_DIM,
    load_scores_json, load_annotations, extract_inner_scores,
    extract_state, has_valid_state, BEHAVIOR_CATEGORIES,
)
from models.qwen_cvwm import QwenCVWM


# ============================================================
# Structured Label Analysis
# ============================================================

def analyze_outer_risk(frame_risk_prob, state_vec, state_available, annotation=None):
    """Analyze exterior (road) risk from model output + vehicle state."""
    risk_score = float(frame_risk_prob)

    if risk_score > 0.3:
        risk_level = "高"
    elif risk_score > 0.15:
        risk_level = "中"
    else:
        risk_level = "低"

    speed = state_vec[0] if state_available else None
    accel_x, accel_y, accel_z = state_vec[1], state_vec[2], state_vec[3]
    pedal = state_vec[4] if state_available else None
    turn = state_vec[5] if state_available else None
    risk_dist = state_vec[6] if state_available else None

    factors = []
    if state_available:
        if speed is not None and speed > 0 and speed < 15:
            factors.append("低速行驶")
        elif speed is not None and speed > 60:
            factors.append("高速行驶")

        total_accel = (accel_x**2 + accel_y**2 + accel_z**2) ** 0.5
        if total_accel > 2.0:
            factors.append("急加减速")
        if accel_x < -1.0:
            factors.append("急刹车")

        if risk_dist is not None and 0 < risk_dist < 10:
            factors.append("跟车距离过近")

        if pedal is not None and pedal > 5:
            factors.append("制动中")

        if turn == 1:
            factors.append("左转/左变道")
        elif turn == 2:
            factors.append("右转/右变道")

    if risk_score > 0.2 and not factors:
        factors.append("前方存在碰撞风险")

    scene = "未知"
    if annotation:
        ego_state = annotation.get("自车行车状态", "")
        weather = annotation.get("天气情况", "")
        scene_parts = []
        if weather and weather != "晴天":
            scene_parts.append(weather)
        if ego_state:
            scene_parts.append(ego_state)
        if scene_parts:
            scene = "·".join(scene_parts)
        else:
            scene = "城市道路"

    result = {
        "等级": risk_level,
        "分数": round(risk_score, 4),
        "因素": factors if factors else ["无明显风险"],
    }
    if state_available and speed is not None:
        result["车速"] = f"{speed:.1f} km/h"
    if scene != "未知":
        result["场景"] = scene

    return result


def analyze_inner_risk(inner_scores_vec, behavior_logits=None):
    """Analyze interior (driver) risk from inner_scores 43-dim vector."""
    scores = {}
    for i, key in enumerate(INNER_SCORE_KEYS):
        scores[key] = float(inner_scores_vec[i])

    # Gaze direction
    gaze_probs = {
        "正前方": scores['ems_normal'],
        "偏左": scores['ems_left'],
        "偏下": scores['ems_down'],
        "偏右": scores['ems_right'],
    }
    gaze_dir = max(gaze_probs, key=gaze_probs.get)
    gaze_conf = gaze_probs[gaze_dir]

    # Eye state
    if scores['eye_close'] > 0.3:
        eye_state = "闭眼"
    elif scores['eye_close'] > 0.1:
        eye_state = "半闭眼(疑似疲劳)"
    else:
        eye_state = "正常"

    # Eyelid openness (low = drowsy)
    eyelid_avg = (scores['eyelid_r'] + scores['eyelid_l']) / 2
    if eyelid_avg < 4.0:
        eye_state = "眼睑低垂(疲劳)"

    # Phone
    phone = scores['phone_phone'] > 0.3
    # Smoking
    smoking = scores['smoke_smoke'] > 0.3

    # Fatigue actions
    fatigue_action = None
    fatigue_scores = {
        "揉眼": scores['relief_rub_eye'],
        "揉额头": scores['relief_rub_forehead'],
        "遮挡下方": scores['relief_cover_lowside'],
    }
    max_fatigue = max(fatigue_scores, key=fatigue_scores.get)
    if fatigue_scores[max_fatigue] > 0.1:
        fatigue_action = max_fatigue

    # Yawning
    if scores['mouth_yawn'] > 0.3:
        fatigue_action = "打哈欠"

    # Expression
    if scores['smile_opensmile'] > 0.5:
        expression = "大笑"
    elif scores['smile_squtsmile'] > 0.5:
        expression = "微笑"
    else:
        expression = "正常"

    # Behavior classification (from model output)
    behavior_class = "正常"
    if behavior_logits is not None:
        beh_idx = int(np.argmax(behavior_logits))
        behavior_class = BEHAVIOR_CATEGORIES[beh_idx]

    # Risk factors
    risk_factors = []
    if gaze_dir != "正前方" and gaze_conf > 0.3:
        risk_factors.append(f"视线{gaze_dir}")
    if eye_state != "正常":
        risk_factors.append(eye_state)
    if phone:
        risk_factors.append("使用手机")
    if smoking:
        risk_factors.append("吸烟")
    if fatigue_action:
        risk_factors.append(fatigue_action)
    if behavior_class not in ["正常", "normal"]:
        risk_factors.append(f"行为异常({behavior_class})")

    return {
        "驾驶员视线": f"{gaze_dir} ({gaze_conf:.0%})",
        "眼睛状态": eye_state,
        "手机使用": phone,
        "吸烟": smoking,
        "疲劳表现": fatigue_action if fatigue_action else "无",
        "表情": expression,
        "行为分类": behavior_class,
        "风险因素": risk_factors if risk_factors else ["正常驾驶"],
    }


def analyze_crossview(outer_result, inner_result, mismatch_prob, frame_risk):
    """Analyze cross-view consistency between road risk and driver behavior."""
    outer_level = outer_result["等级"]
    inner_factors = inner_result["风险因素"]
    has_inner_risk = inner_factors != ["正常驾驶"]
    has_outer_risk = outer_level in ["高", "中"]

    if has_outer_risk and has_inner_risk:
        consistency = "高度不一致"
        description = f"车外{'/'.join(outer_result['因素'])}，同时驾驶员{'/'.join(inner_factors[:2])}，未及时关注路况"
        danger = "高"
    elif has_outer_risk and not has_inner_risk:
        consistency = "一致(应对中)"
        description = "车外存在风险，驾驶员注意力正常"
        danger = "中"
    elif not has_outer_risk and has_inner_risk:
        consistency = "潜在风险"
        description = f"当前路况平稳但驾驶员{'/'.join(inner_factors[:2])}，存在潜在隐患"
        danger = "低"
    else:
        consistency = "一致(安全)"
        description = "路况平稳，驾驶员状态正常"
        danger = "低"

    return {
        "一致性": consistency,
        "mismatch分数": round(float(mismatch_prob), 4),
        "分析": description,
        "危险等级": danger,
    }


def get_warning_level(frame_risk, crossview_danger):
    """Determine overall warning level."""
    if frame_risk > 0.3 or crossview_danger == "高":
        return "红色预警"
    elif frame_risk > 0.15 or crossview_danger == "中":
        return "橙色预警"
    elif frame_risk > 0.08:
        return "黄色提示"
    else:
        return "正常"


# ============================================================
# VLM Text Generation
# ============================================================

def generate_vlm_description(model, processor, outer_img_path, inner_img_path,
                             structured_labels, device):
    """Generate natural language scene description using VLM backbone."""
    outer_img = Image.open(outer_img_path).convert('RGB')
    inner_img = Image.open(inner_img_path).convert('RGB')

    # Build structured context for the prompt
    outer_info = structured_labels["车外风险"]
    inner_info = structured_labels["车内风险"]
    crossview_info = structured_labels["内外关联"]

    context = (
        f"检测结果: 车外风险{outer_info['等级']}({','.join(outer_info['因素'])}), "
        f"驾驶员{','.join(inner_info['风险因素'])}, "
        f"内外关联:{crossview_info['一致性']}"
    )

    messages = [
        {"role": "system", "content": "你是专业的驾驶安全分析师。请根据车外路况图片、车内驾驶员图片和AI检测结果，用中文给出简要的风险分析描述。"},
        {"role": "user", "content": [
            {"type": "text", "text": "车外路况:"},
            {"type": "image", "image": outer_img},
            {"type": "text", "text": "车内驾驶员:"},
            {"type": "image", "image": inner_img},
            {"type": "text", "text": (
                f"{context}\n\n"
                "请用2-3句话描述当前场景，要求：\n"
                "1. 描述车外环境，指出风险对象的具体位置（正前方/偏左/偏右/左前方/右前方）\n"
                "2. 描述驾驶员当前状态和行为\n"
                "3. 给出综合风险判断"
            )},
        ]},
    ]

    # Tokenize
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v
              for k, v in inputs.items()}

    # Generate
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
        output_ids = model.backbone.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=False,
            temperature=1.0,
            pad_token_id=processor.tokenizer.pad_token_id or 0,
        )

    # Decode only new tokens
    input_len = inputs['input_ids'].shape[1]
    generated_ids = output_ids[0, input_len:]
    description = processor.tokenizer.decode(generated_ids, skip_special_tokens=True)

    return description.strip()


# ============================================================
# Main Inference Pipeline
# ============================================================

def run_rich_inference(args):
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load config
    with open('configs/experiments.yaml') as f:
        all_cfg = yaml.safe_load(f)
    shared = all_cfg['shared']
    exp = all_cfg['experiments'][args.experiment]
    cfg = {}
    for k, v in shared.items():
        cfg[k] = v
    for k, v in exp.items():
        if k in cfg and isinstance(cfg[k], dict) and isinstance(v, dict):
            cfg[k] = {**cfg[k], **v}
        else:
            cfg[k] = v

    # Load processor
    backbone = cfg['model']['backbone']
    img_size = cfg['data']['img_size']
    print(f"Loading processor from {backbone}...")
    processor = AutoProcessor.from_pretrained(
        backbone, trust_remote_code=True,
        min_pixels=img_size * img_size, max_pixels=img_size * img_size * 4,
    )

    # Build model
    print("Building model...")
    model = QwenCVWM(cfg)
    if not cfg['model'].get('load_in_4bit', False):
        model = model.to(device)
    else:
        backbone_device = next(model.backbone.parameters()).device
        backbone_param_ids = set(id(p) for p in model.backbone.parameters())
        for name, module in model.named_children():
            if name != 'backbone':
                module.to(backbone_device)
        for name, param in model.named_parameters():
            if id(param) not in backbone_param_ids and param.device != backbone_device:
                param.data = param.data.to(backbone_device)

    # Load checkpoint
    ckpt_path = args.checkpoint
    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model'], strict=False)
    model.eval()
    print(f"Model loaded. Val AUC: {ckpt.get('best_auc', 'N/A'):.4f}")

    # Build dataset
    data_root = Path(cfg['data']['root'])
    splits = split_folders(cfg['data']['root'], cfg['data']['train_ratio'],
                           cfg['data']['val_ratio'], cfg['data']['seed'])

    ds = QwenCVWMDataset(
        folder_list=splits['test'][:100],
        data_root=cfg['data']['root'],
        processor=processor,
        seq_len=cfg['data']['seq_len'],
        img_size=img_size,
        mode='test',
    )

    # Select samples with positive labels
    selected = []
    for i in range(min(len(ds), 500)):
        item = ds[i]
        if item['frame_labels'].sum() > 0:
            selected.append(i)
        if len(selected) >= args.n_samples:
            break
    # Fill remaining with negative
    if len(selected) < args.n_samples:
        for i in range(min(len(ds), 500)):
            if i not in selected:
                selected.append(i)
            if len(selected) >= args.n_samples:
                break

    print(f"Running rich inference on {len(selected)} samples...")

    # Output directory
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    collate = partial(collate_fn, processor=processor)
    all_results = []

    for sample_idx in selected:
        item = ds[sample_idx]
        folder = item['folder']

        # Get annotation
        annotation = load_annotations(data_root / folder)
        anno_dict = {}
        if annotation:
            anno_dict = {
                "碰撞对象": annotation.get("碰撞对象类别", ""),
                "自车行车状态": annotation.get("自车行车状态", ""),
                "天气情况": annotation.get("天气情况", ""),
                "环境光线": annotation.get("环境光线", ""),
            }

        # Run model forward
        batch = collate([item])
        batch_gpu = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}

        with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
            outputs = model(batch_gpu)

        # Extract predictions
        frame_risk_probs = torch.sigmoid(outputs['frame_risk'][0]).float().cpu().numpy()
        video_risk_prob = torch.sigmoid(outputs['video_risk'][0]).float().cpu().item()
        mismatch_probs = torch.sigmoid(outputs['mismatch_risk'][0]).float().cpu().numpy()
        temporal_probs = torch.sigmoid(outputs['temporal_risk'][0]).float().cpu().numpy()
        behavior_logits_all = outputs['behavior_logits'][0].float().cpu().numpy()  # [T, 6]

        # Get raw data for this sample
        folder_data = ds.folder_data[folder]
        scores = folder_data['scores']
        frame_keys = folder_data['frame_keys']
        start = ds.samples[sample_idx][1]
        seq_len = ds.samples[sample_idx][2]
        actual_keys = frame_keys[start:start + seq_len]
        while len(actual_keys) < 8:
            actual_keys.append(actual_keys[-1])

        sample_result = {
            "video": folder,
            "annotation": anno_dict,
            "video_risk": round(video_risk_prob, 4),
            "timesteps": [],
        }

        # Per-timestep analysis
        for t in range(min(8, len(actual_keys))):
            fk = actual_keys[t]
            entry = scores[fk]

            # Paths
            outer_path = data_root / folder / 'imgs' / fk
            inner_name = entry.get('inner', '')
            inner_path = data_root / folder / 'inner_imgs' / inner_name

            # State
            state_vec = item['states'][t].numpy()
            state_available = item['state_masks'][t].item() > 0.5

            # Inner scores
            inner_scores_vec = item['inner_scores'][t].numpy()

            # Model outputs for this frame
            frame_risk = frame_risk_probs[t]
            mismatch = mismatch_probs[t]
            behavior_logits = behavior_logits_all[t]

            # === Structured labels ===
            outer_risk = analyze_outer_risk(frame_risk, state_vec, state_available, anno_dict)
            inner_risk = analyze_inner_risk(inner_scores_vec, behavior_logits)
            crossview = analyze_crossview(outer_risk, inner_risk, mismatch, frame_risk)
            warning = get_warning_level(frame_risk, crossview["危险等级"])

            ts_result = {
                "timestep": f"T{t}",
                "frame_key": fk,
                "outer_image": str(outer_path),
                "inner_image": str(inner_path),
                "ground_truth": {
                    "frame_label": round(float(item['frame_labels'][t]), 2),
                    "video_label": float(item['video_label']),
                },
                "车外风险": outer_risk,
                "车内风险": inner_risk,
                "内外关联": crossview,
                "综合风险": {
                    "帧级风险分数": round(float(frame_risk), 4),
                    "时序风险": round(float(temporal_probs[t]), 4),
                    "预警等级": warning,
                },
            }

            # === VLM Description (only for high-risk or positive frames) ===
            if args.vlm_describe and (frame_risk > 0.15 or item['frame_labels'][t] > 0.5):
                try:
                    structured_labels = {
                        "车外风险": outer_risk,
                        "车内风险": inner_risk,
                        "内外关联": crossview,
                    }
                    vlm_desc = generate_vlm_description(
                        model, processor,
                        str(outer_path), str(inner_path),
                        structured_labels, device,
                    )
                    ts_result["VLM场景描述"] = vlm_desc
                except Exception as e:
                    ts_result["VLM场景描述"] = f"[生成失败: {e}]"

            sample_result["timesteps"].append(ts_result)

        all_results.append(sample_result)

        # Print summary
        print(f"\n{'='*70}")
        print(f"[{folder}] 视频风险={video_risk_prob:.4f} | 标注: {anno_dict.get('碰撞对象', 'N/A')}")
        print(f"{'T':>3} {'GT':>5} {'风险':>6} {'等级':>4} {'驾驶员':>12} {'关联':>10} {'预警':>8}")
        print(f"{'-'*60}")
        for ts in sample_result["timesteps"]:
            gt = ts["ground_truth"]["frame_label"]
            risk = ts["综合风险"]["帧级风险分数"]
            level = ts["车外风险"]["等级"]
            driver = ts["车内风险"]["驾驶员视线"][:8]
            cross = ts["内外关联"]["危险等级"]
            warn = ts["综合风险"]["预警等级"]
            desc = ts.get("VLM场景描述", "")[:30] if ts.get("VLM场景描述") else ""
            print(f"{ts['timestep']:>3} {gt:>5.2f} {risk:>6.4f} {level:>4} {driver:>12} {cross:>10} {warn:>8}")
            if desc:
                print(f"    VLM: {desc}...")

    # Save
    with open(out_dir / "rich_results.json", 'w') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)
    print(f"\nResults saved to: {out_dir.resolve()}/rich_results.json")


def main():
    p = argparse.ArgumentParser(description='CVWM Rich Inference')
    p.add_argument('--experiment', type=str, default='vlm_qwen25vl_7b')
    p.add_argument('--checkpoint', type=str,
                   default='outputs/vlm_qwen25vl_7b/best_model.pth')
    p.add_argument('--gpu', type=str, default='0')
    p.add_argument('--n_samples', type=int, default=3)
    p.add_argument('--output', type=str, default='data_sample_demo/rich_inference_results')
    p.add_argument('--vlm_describe', action='store_true', default=True,
                   help='Generate VLM text descriptions for high-risk frames')
    p.add_argument('--no_vlm', dest='vlm_describe', action='store_false')
    args = p.parse_args()
    run_rich_inference(args)


if __name__ == '__main__':
    main()
