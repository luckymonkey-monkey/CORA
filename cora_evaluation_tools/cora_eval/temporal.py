"""FAR-constrained video detection and lead-time evaluation."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd

from .metrics import threshold_for_target_far, threshold_metrics


def pre_event_protocol_mask(table: pd.DataFrame) -> pd.Series:
    """Keep negative clips and frames no later than a positive clip's event."""
    if "event_time_s" not in table.columns:
        raise ValueError("event_time_s is required for temporal evaluation")
    event_time = pd.to_numeric(table["event_time_s"], errors="coerce")
    timestamp = pd.to_numeric(table["timestamp_s"], errors="raise")
    return event_time.isna() | (timestamp <= event_time)


def non_event_reference_mask(table: pd.DataFrame) -> pd.Series:
    """Select pre-event frames carrying a zero frame label."""
    return pre_event_protocol_mask(table) & (table["label"].astype(float) <= 0.5)


def compute_video_dlt(
    table: pd.DataFrame,
    threshold: float,
    *,
    minimum_lead_s: float = 1.0,
) -> dict[str, float | int]:
    """Compute video recall, false alarms, and unconditional detection lead time."""
    if "event_time_s" not in table.columns:
        raise ValueError("event_time_s is required for temporal evaluation")
    if minimum_lead_s < 0:
        raise ValueError("minimum_lead_s must be non-negative")

    lead_times: list[float] = []
    detected_by_event: list[bool] = []
    detected_early: list[bool] = []
    negative_alarms: list[bool] = []

    for _, clip in table.groupby("clip_id", sort=False):
        event_values = pd.to_numeric(
            clip["event_time_s"], errors="coerce"
        ).dropna()
        scores = clip["score"].to_numpy(dtype=float)
        timestamps = clip["timestamp_s"].to_numpy(dtype=float)
        if event_values.empty:
            negative_alarms.append(bool(np.any(scores >= threshold)))
            continue

        event_time = float(event_values.iloc[0])
        if not np.allclose(event_values.to_numpy(dtype=float), event_time):
            raise ValueError("event_time_s is inconsistent within a clip")
        eligible = timestamps <= event_time
        alarm_times = timestamps[eligible & (scores >= threshold)]
        by_event = len(alarm_times) > 0
        detected_by_event.append(by_event)
        if by_event:
            first_alarm = float(np.min(alarm_times))
            lead = max(0.0, event_time - first_alarm)
        else:
            lead = 0.0
        lead_times.append(lead)
        detected_early.append(lead > 0.0)

    lead = np.asarray(lead_times, dtype=float)
    detected = np.asarray(detected_by_event, dtype=bool)
    early = np.asarray(detected_early, dtype=bool)
    detected_only = lead[early]
    return {
        "collision_video_count": int(len(lead)),
        "negative_video_count": int(len(negative_alarms)),
        "video_collision_recall": (
            float(detected.mean()) if len(detected) else 0.0
        ),
        "video_early_detection_ratio": (
            float(early.mean()) if len(early) else 0.0
        ),
        "video_false_alarm_rate": (
            float(np.mean(negative_alarms)) if negative_alarms else 0.0
        ),
        "dlt_mean_s": float(lead.mean()) if len(lead) else 0.0,
        "dlt_median_s": float(np.median(lead)) if len(lead) else 0.0,
        "dlt_mean_detected_only_s": (
            float(detected_only.mean()) if len(detected_only) else 0.0
        ),
        "dlt_median_detected_only_s": (
            float(np.median(detected_only)) if len(detected_only) else 0.0
        ),
        "dlt_at_least_minimum_fraction": (
            float(np.mean(lead >= minimum_lead_s)) if len(lead) else 0.0
        ),
        "minimum_lead_s": float(minimum_lead_s),
    }


def evaluate_far_constrained_dlt(
    validation: pd.DataFrame,
    test: pd.DataFrame,
    *,
    target_fars: Iterable[float] = (0.01,),
    minimum_lead_s: float = 1.0,
) -> dict[str, Any]:
    """Calibrate FAR thresholds on validation and evaluate test once."""
    validation_mask = pre_event_protocol_mask(validation)
    test_mask = pre_event_protocol_mask(test)
    validation_protocol = validation.loc[validation_mask]
    test_protocol = test.loc[test_mask]
    validation_reference = validation.loc[non_event_reference_mask(validation)]
    if validation_reference.empty:
        raise ValueError("validation has no pre-event non-event reference frames")

    results: dict[str, Any] = {
        "protocol": (
            "validation-calibrated empirical FAR threshold; post-event frames "
            "excluded; threshold frozen before test evaluation"
        ),
        "validation_protocol_frames": int(len(validation_protocol)),
        "validation_reference_frames": int(len(validation_reference)),
        "test_protocol_frames": int(len(test_protocol)),
        "operating_points": {},
    }
    for target_far in target_fars:
        target = float(target_far)
        threshold = threshold_for_target_far(
            validation_reference["score"],
            np.zeros(len(validation_reference), dtype=np.int8),
            target,
        )
        validation_metrics = threshold_metrics(
            validation_protocol["label"],
            validation_protocol["score"],
            threshold,
        )
        test_metrics = threshold_metrics(
            test_protocol["label"],
            test_protocol["score"],
            threshold,
        )
        results["operating_points"][f"far_{target:g}"] = {
            "target_validation_far": target,
            "threshold_from_validation": float(threshold),
            "validation_frame_metrics": validation_metrics,
            "test_frame_metrics": test_metrics,
            "test_video_metrics": compute_video_dlt(
                test,
                threshold,
                minimum_lead_s=minimum_lead_s,
            ),
        }
    return results

