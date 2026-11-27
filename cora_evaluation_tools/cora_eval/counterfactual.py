"""Counterfactual and factorial interaction summaries."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _bootstrap_mean(
    values: np.ndarray,
    *,
    iterations: int,
    seed: int,
) -> tuple[float, list[float]]:
    if len(values) == 0:
        raise ValueError("no paired values are available")
    rng = np.random.default_rng(seed)
    estimates = np.empty(iterations, dtype=float)
    for index in range(iterations):
        estimates[index] = rng.choice(values, size=len(values), replace=True).mean()
    return float(values.mean()), [
        float(np.quantile(estimates, 0.025)),
        float(np.quantile(estimates, 0.975)),
    ]


def paired_intervention_summary(
    table: pd.DataFrame,
    *,
    reference_condition: str = "original",
    pair_column: str = "pair_id",
    condition_column: str = "condition",
    value_column: str = "score",
    iterations: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare each intervention with the paired reference condition."""
    required = {pair_column, condition_column, value_column}
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(f"missing columns: {', '.join(sorted(missing))}")
    pivot = table.pivot_table(
        index=pair_column,
        columns=condition_column,
        values=value_column,
        aggfunc="mean",
    )
    if reference_condition not in pivot.columns:
        raise ValueError(f"reference condition not found: {reference_condition}")

    summaries: dict[str, Any] = {}
    for condition in pivot.columns:
        if condition == reference_condition:
            continue
        paired = pivot[[reference_condition, condition]].dropna()
        deltas = (
            paired[condition].to_numpy(dtype=float)
            - paired[reference_condition].to_numpy(dtype=float)
        )
        if not len(deltas):
            continue
        mean, ci95 = _bootstrap_mean(
            deltas, iterations=iterations, seed=seed
        )
        summaries[str(condition)] = {
            "paired_count": int(len(deltas)),
            "mean_intervention_minus_reference": mean,
            "median_intervention_minus_reference": float(np.median(deltas)),
            "ci95": ci95,
            "fraction_above_zero": float(np.mean(deltas > 0.0)),
        }
    return {
        "reference_condition": reference_condition,
        "iterations": int(iterations),
        "seed": int(seed),
        "interventions": summaries,
    }


def _factorial_statistic(
    table: pd.DataFrame,
    *,
    road_column: str,
    adequate_column: str,
    outcome_column: str,
) -> tuple[float, dict[str, float]]:
    cells: dict[str, float] = {}
    for road in (0, 1):
        for adequate in (0, 1):
            mask = (
                (table[road_column].astype(int) == road)
                & (table[adequate_column].astype(int) == adequate)
            )
            values = table.loc[mask, outcome_column].to_numpy(dtype=float)
            if not len(values):
                raise ValueError(
                    f"empty factorial cell: road={road}, adequate={adequate}"
                )
            cells[f"road_{road}_adequate_{adequate}"] = float(values.mean())
    interaction = (
        cells["road_1_adequate_0"]
        - cells["road_1_adequate_1"]
        - cells["road_0_adequate_0"]
        + cells["road_0_adequate_1"]
    )
    return float(interaction), cells


def factorial_interaction(
    table: pd.DataFrame,
    *,
    road_column: str = "road_demand",
    adequate_column: str = "response_adequate",
    outcome_column: str = "outcome",
    cluster_column: str = "pair_id",
    iterations: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Estimate a 2-by-2 difference-in-differences interaction."""
    required = {road_column, adequate_column, outcome_column}
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(f"missing columns: {', '.join(sorted(missing))}")
    point, cells = _factorial_statistic(
        table,
        road_column=road_column,
        adequate_column=adequate_column,
        outcome_column=outcome_column,
    )

    rng = np.random.default_rng(seed)
    estimates = np.full(iterations, np.nan, dtype=float)
    if cluster_column in table.columns:
        cluster_ids = table[cluster_column].drop_duplicates().to_numpy()
        groups = {
            cluster_id: group
            for cluster_id, group in table.groupby(cluster_column, sort=False)
        }
        for index in range(iterations):
            sampled_ids = rng.choice(
                cluster_ids, size=len(cluster_ids), replace=True
            )
            sampled = pd.concat(
                [groups[cluster_id] for cluster_id in sampled_ids],
                ignore_index=True,
            )
            try:
                estimates[index], _ = _factorial_statistic(
                    sampled,
                    road_column=road_column,
                    adequate_column=adequate_column,
                    outcome_column=outcome_column,
                )
            except ValueError:
                continue
    else:
        for index in range(iterations):
            sampled_indices = rng.integers(0, len(table), size=len(table))
            sampled = table.iloc[sampled_indices]
            try:
                estimates[index], _ = _factorial_statistic(
                    sampled,
                    road_column=road_column,
                    adequate_column=adequate_column,
                    outcome_column=outcome_column,
                )
            except ValueError:
                continue
    finite = estimates[np.isfinite(estimates)]
    if not len(finite):
        raise ValueError("bootstrap samples did not cover all factorial cells")
    return {
        "definition": (
            "(high-road inadequate - high-road adequate) - "
            "(low-road inadequate - low-road adequate)"
        ),
        "cell_means": cells,
        "interaction": point,
        "ci95": [
            float(np.quantile(finite, 0.025)),
            float(np.quantile(finite, 0.975)),
        ],
        "bootstrap_valid_iterations": int(len(finite)),
        "seed": int(seed),
    }

