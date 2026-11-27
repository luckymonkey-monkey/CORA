"""Classification, ranking, calibration, and threshold utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


EPSILON = 1e-12


def _binary_arrays(
    labels: np.ndarray | pd.Series,
    scores: np.ndarray | pd.Series,
) -> tuple[np.ndarray, np.ndarray]:
    y_true = (np.asarray(labels).reshape(-1).astype(float) > 0.5).astype(np.int8)
    y_score = np.asarray(scores).reshape(-1).astype(np.float64)
    if len(y_true) != len(y_score):
        raise ValueError("labels and scores have different lengths")
    if not np.isfinite(y_score).all():
        raise ValueError("scores contain non-finite values")
    if np.any((y_score < 0.0) | (y_score > 1.0)):
        raise ValueError("scores must lie in [0, 1]")
    return y_true, y_score


def ranking_metrics(
    labels: np.ndarray | pd.Series,
    scores: np.ndarray | pd.Series,
) -> dict[str, float | None]:
    """Compute threshold-free binary ranking metrics."""
    y_true, y_score = _binary_arrays(labels, scores)
    if len(np.unique(y_true)) < 2:
        return {"average_precision": None, "roc_auc": None}
    return {
        "average_precision": float(average_precision_score(y_true, y_score)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
    }


def threshold_metrics(
    labels: np.ndarray | pd.Series,
    scores: np.ndarray | pd.Series,
    threshold: float,
) -> dict[str, float | int]:
    """Compute binary metrics at a fixed operating threshold."""
    y_true, y_score = _binary_arrays(labels, scores)
    predicted = (y_score >= float(threshold)).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(
        y_true, predicted, labels=[0, 1]
    ).ravel()
    negative_count = tn + fp
    positive_count = tp + fn
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "specificity": float(tn / negative_count) if negative_count else 0.0,
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "false_alarm_rate": float(fp / negative_count) if negative_count else 0.0,
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
        "positive_count": int(positive_count),
        "negative_count": int(negative_count),
    }


def calibration_metrics(
    labels: np.ndarray | pd.Series,
    scores: np.ndarray | pd.Series,
    *,
    bins: int = 10,
) -> dict[str, float | int]:
    """Compute Brier score, Bernoulli NLL, and equal-width ECE."""
    if bins < 2:
        raise ValueError("bins must be at least 2")
    y_true, y_score = _binary_arrays(labels, scores)
    clipped = np.clip(y_score, EPSILON, 1.0 - EPSILON)
    brier = np.mean((y_score - y_true) ** 2)
    nll = -np.mean(
        y_true * np.log(clipped) + (1 - y_true) * np.log(1.0 - clipped)
    )
    edges = np.linspace(0.0, 1.0, bins + 1)
    assignments = np.minimum(np.digitize(y_score, edges[1:-1]), bins - 1)
    ece = 0.0
    occupied = 0
    for index in range(bins):
        mask = assignments == index
        if not np.any(mask):
            continue
        occupied += 1
        ece += float(mask.mean()) * abs(
            float(y_score[mask].mean()) - float(y_true[mask].mean())
        )
    return {
        "brier": float(brier),
        "negative_log_likelihood": float(nll),
        "expected_calibration_error": float(ece),
        "calibration_bins": int(bins),
        "occupied_bins": int(occupied),
    }


def select_f1_threshold(
    labels: np.ndarray | pd.Series,
    scores: np.ndarray | pd.Series,
) -> tuple[float, float]:
    """Select the maximum-F1 threshold on a calibration split."""
    y_true, y_score = _binary_arrays(labels, scores)
    if len(np.unique(y_true)) < 2:
        return 0.5, float(f1_score(y_true, y_score >= 0.5, zero_division=0))
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    if len(thresholds) == 0:
        return 0.5, 0.0
    f1_values = 2.0 * precision[:-1] * recall[:-1] / np.maximum(
        precision[:-1] + recall[:-1], EPSILON
    )
    best = int(np.nanargmax(f1_values))
    return float(thresholds[best]), float(f1_values[best])


def threshold_for_target_far(
    scores: np.ndarray | pd.Series,
    labels: np.ndarray | pd.Series,
    target_far: float,
) -> float:
    """Choose an empirical threshold guaranteeing FAR no greater than target."""
    if not 0.0 <= target_far <= 1.0:
        raise ValueError("target_far must lie in [0, 1]")
    y_true, y_score = _binary_arrays(labels, scores)
    negatives = y_score[y_true == 0]
    if len(negatives) == 0:
        raise ValueError("no negative samples are available for FAR calibration")
    descending = np.sort(negatives)[::-1]
    allowed_false_positives = int(np.floor(target_far * len(descending)))
    if allowed_false_positives <= 0:
        return float(np.nextafter(descending[0], np.inf))
    if allowed_false_positives >= len(descending):
        return float(np.nextafter(descending[-1], -np.inf))
    return float(
        np.nextafter(descending[allowed_false_positives], np.inf)
    )


def evaluate_scores(
    labels: np.ndarray | pd.Series,
    scores: np.ndarray | pd.Series,
    *,
    threshold: float,
    calibration_bins: int = 10,
) -> dict[str, Any]:
    """Return ranking, operating-point, and calibration metrics."""
    return {
        "sample_count": int(len(np.asarray(labels).reshape(-1))),
        "positive_fraction": float(
            (np.asarray(labels).reshape(-1).astype(float) > 0.5).mean()
        ),
        "ranking": ranking_metrics(labels, scores),
        "operating_point": threshold_metrics(labels, scores, threshold),
        "calibration": calibration_metrics(
            labels, scores, bins=calibration_bins
        ),
    }


def aggregate_video_scores(table: pd.DataFrame) -> pd.DataFrame:
    """Aggregate frame predictions to one maximum score per clip."""
    required = {"clip_id", "label", "score"}
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(f"missing columns: {', '.join(sorted(missing))}")
    aggregation: dict[str, str] = {"label": "max", "score": "max"}
    if "event_time_s" in table.columns:
        aggregation["event_time_s"] = "max"
    return (
        table.groupby("clip_id", as_index=False, sort=False)
        .agg(aggregation)
        .reset_index(drop=True)
    )
