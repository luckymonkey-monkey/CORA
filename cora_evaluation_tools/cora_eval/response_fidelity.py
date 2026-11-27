"""Response-prediction fidelity with a validation-fitted reference."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "split",
    "sample_id",
    "dimension",
    "target",
    "prediction",
}


def _mae(values: pd.DataFrame, prediction_column: str) -> float:
    return float(
        np.mean(
            np.abs(
                values[prediction_column].to_numpy(dtype=float)
                - values["target"].to_numpy(dtype=float)
            )
        )
    )


def evaluate_response_fidelity(
    table: pd.DataFrame,
    *,
    validation_split: str = "validation",
    test_split: str = "test",
    group_column: str = "group",
) -> dict[str, Any]:
    """Evaluate response predictions against a validation-mean baseline."""
    missing = REQUIRED_COLUMNS.difference(table.columns)
    if missing:
        raise ValueError(f"missing columns: {', '.join(sorted(missing))}")
    working = table.copy()
    for column in ("target", "prediction"):
        working[column] = pd.to_numeric(working[column], errors="raise")
        if not np.isfinite(working[column].to_numpy(dtype=float)).all():
            raise ValueError(f"{column} contains non-finite values")

    validation = working.loc[working["split"] == validation_split].copy()
    test = working.loc[working["split"] == test_split].copy()
    if validation.empty or test.empty:
        raise ValueError("both validation and test response rows are required")

    validation_means = (
        validation.groupby("dimension", as_index=False)["target"]
        .mean()
        .rename(columns={"target": "constant_prediction"})
    )
    test = test.merge(
        validation_means,
        on="dimension",
        how="left",
        validate="many_to_one",
    )
    if test["constant_prediction"].isna().any():
        missing_dimensions = sorted(
            test.loc[test["constant_prediction"].isna(), "dimension"]
            .astype(str)
            .unique()
            .tolist()
        )
        raise ValueError(
            "test dimensions absent from validation: "
            + ", ".join(missing_dimensions)
        )

    model_mae = _mae(test, "prediction")
    constant_mae = _mae(test, "constant_prediction")
    result: dict[str, Any] = {
        "protocol": (
            "dimension-wise constant fitted on validation targets and frozen "
            "before one test evaluation"
        ),
        "validation_rows": int(len(validation)),
        "test_rows": int(len(test)),
        "dimension_count": int(test["dimension"].nunique()),
        "model_mae": model_mae,
        "validation_constant_mae": constant_mae,
        "skill_vs_validation_constant": (
            float(1.0 - model_mae / constant_mae)
            if constant_mae > 0.0
            else None
        ),
        "per_dimension": {},
        "per_group": {},
    }

    for dimension, rows in test.groupby("dimension", sort=True):
        dimension_model_mae = _mae(rows, "prediction")
        dimension_constant_mae = _mae(rows, "constant_prediction")
        result["per_dimension"][str(dimension)] = {
            "rows": int(len(rows)),
            "model_mae": dimension_model_mae,
            "validation_constant_mae": dimension_constant_mae,
            "skill_vs_validation_constant": (
                float(1.0 - dimension_model_mae / dimension_constant_mae)
                if dimension_constant_mae > 0.0
                else None
            ),
        }

    if group_column in test.columns:
        for group, rows in test.groupby(group_column, sort=True):
            group_model_mae = _mae(rows, "prediction")
            group_constant_mae = _mae(rows, "constant_prediction")
            result["per_group"][str(group)] = {
                "rows": int(len(rows)),
                "model_mae": group_model_mae,
                "validation_constant_mae": group_constant_mae,
                "skill_vs_validation_constant": (
                    float(1.0 - group_model_mae / group_constant_mae)
                    if group_constant_mae > 0.0
                    else None
                ),
            }
    return result

