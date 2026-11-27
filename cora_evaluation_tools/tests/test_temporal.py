import pandas as pd

from cora_eval.temporal import (
    compute_video_dlt,
    evaluate_far_constrained_dlt,
    pre_event_protocol_mask,
)


def _table(split: str) -> pd.DataFrame:
    rows = []
    positive_scores = [0.05, 0.10, 0.70, 0.90, 0.20]
    negative_scores = [0.02, 0.03, 0.04, 0.05, 0.06]
    for frame, score in enumerate(positive_scores):
        rows.append(
            {
                "clip_id": f"{split}_positive",
                "frame_index": frame,
                "timestamp_s": float(frame),
                "event_time_s": 3.0,
                "label": int(frame >= 2 and frame <= 3),
                "score": score,
                "split": split,
                "model": "method",
            }
        )
    for frame, score in enumerate(negative_scores):
        rows.append(
            {
                "clip_id": f"{split}_negative",
                "frame_index": frame,
                "timestamp_s": float(frame),
                "event_time_s": None,
                "label": 0,
                "score": score,
                "split": split,
                "model": "method",
            }
        )
    return pd.DataFrame(rows)


def test_post_event_frames_are_excluded():
    table = _table("validation")
    mask = pre_event_protocol_mask(table)

    positive = table["clip_id"].str.endswith("positive")
    assert int((mask & positive).sum()) == 4


def test_far_dlt_uses_validation_threshold_and_video_aggregation():
    validation = _table("validation")
    test = _table("test")
    result = evaluate_far_constrained_dlt(
        validation,
        test,
        target_fars=[0.2],
        minimum_lead_s=1.0,
    )
    video = result["operating_points"]["far_0.2"]["test_video_metrics"]

    assert video["video_collision_recall"] == 1.0
    assert video["dlt_at_least_minimum_fraction"] == 1.0
    assert compute_video_dlt(test, threshold=0.5)["dlt_mean_s"] == 1.0

