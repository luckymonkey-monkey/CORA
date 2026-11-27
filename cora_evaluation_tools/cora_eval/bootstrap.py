"""Paired cluster bootstrap comparisons for prediction tables."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


MetricFunction = Callable[[np.ndarray, np.ndarray], float]


def _average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(average_precision_score(labels, scores))


def _roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def _brier(labels: np.ndarray, scores: np.ndarray) -> float:
    return float(np.mean((scores - labels) ** 2))


METRICS: dict[str, MetricFunction] = {
    "average_precision": _average_precision,
    "roc_auc": _roc_auc,
    "brier": _brier,
}


def align_prediction_tables(
    control: pd.DataFrame,
    method: pd.DataFrame,
) -> pd.DataFrame:
    """Align two result tables by split, clip, and frame identity."""
    keys = ["split", "clip_id", "frame_index"]
    required = set(keys + ["label", "score"])
    for name, table in (("control", control), ("method", method)):
        missing = required.difference(table.columns)
        if missing:
            raise ValueError(
                f"{name} table is missing: {', '.join(sorted(missing))}"
            )
    aligned = control[keys + ["label", "score"]].merge(
        method[keys + ["label", "score"]],
        on=keys,
        how="inner",
        suffixes=("_control", "_method"),
        validate="one_to_one",
    )
    if len(aligned) != len(control) or len(aligned) != len(method):
        raise ValueError("prediction tables do not contain identical frame identities")
    if not np.array_equal(
        aligned["label_control"].to_numpy(),
        aligned["label_method"].to_numpy(),
    ):
        raise ValueError("aligned prediction tables contain different labels")
    return aligned


def _metric_delta(
    table: pd.DataFrame,
    metric: MetricFunction,
) -> float:
    labels = table["label_control"].to_numpy(dtype=np.int8)
    control = table["score_control"].to_numpy(dtype=float)
    method = table["score_method"].to_numpy(dtype=float)
    return metric(labels, method) - metric(labels, control)


def paired_cluster_bootstrap(
    control: pd.DataFrame,
    method: pd.DataFrame,
    *,
    metrics: Iterable[str] = ("average_precision", "roc_auc", "brier"),
    iterations: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Bootstrap paired model deltas by resampling complete clips."""
    if iterations < 100:
        raise ValueError("iterations must be at least 100")
    aligned = align_prediction_tables(control, method)
    clips = aligned["clip_id"].drop_duplicates().to_numpy()
    if len(clips) < 2:
        raise ValueError("at least two clips are required")
    groups = {
        clip_id: group.reset_index(drop=True)
        for clip_id, group in aligned.groupby("clip_id", sort=False)
    }
    rng = np.random.default_rng(seed)
    selected_metrics: dict[str, MetricFunction] = {}
    for name in metrics:
        if name not in METRICS:
            raise ValueError(f"unsupported metric: {name}")
        selected_metrics[name] = METRICS[name]

    point = {
        name: _metric_delta(aligned, function)
        for name, function in selected_metrics.items()
    }
    samples = {
        name: np.full(iterations, np.nan, dtype=float)
        for name in selected_metrics
    }
    for index in range(iterations):
        sampled_ids = rng.choice(clips, size=len(clips), replace=True)
        sampled = pd.concat(
            [groups[clip_id] for clip_id in sampled_ids],
            ignore_index=True,
        )
        for name, function in selected_metrics.items():
            samples[name][index] = _metric_delta(sampled, function)

    summaries: dict[str, Any] = {}
    for name, values in samples.items():
        finite = values[np.isfinite(values)]
        if not len(finite):
            summaries[name] = {
                "delta_method_minus_control": point[name],
                "ci95": [None, None],
                "probability_delta_above_zero": None,
            }
            continue
        summaries[name] = {
            "delta_method_minus_control": float(point[name]),
            "ci95": [
                float(np.quantile(finite, 0.025)),
                float(np.quantile(finite, 0.975)),
            ],
            "probability_delta_above_zero": float(np.mean(finite > 0.0)),
        }
    return {
        "protocol": "paired cluster bootstrap over complete clips",
        "clip_count": int(len(clips)),
        "frame_count": int(len(aligned)),
        "iterations": int(iterations),
        "seed": int(seed),
        "metrics": summaries,
    }

