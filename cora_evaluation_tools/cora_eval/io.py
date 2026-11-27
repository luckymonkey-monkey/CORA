"""Input validation and JSON serialization helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


REQUIRED_PREDICTION_COLUMNS = {
    "clip_id",
    "frame_index",
    "timestamp_s",
    "label",
    "score",
    "split",
}


def read_csv(path: str | Path) -> pd.DataFrame:
    """Read a CSV table without interpreting identifiers as an index."""
    return pd.read_csv(Path(path), keep_default_na=True)


def audit_prediction_table(table: pd.DataFrame) -> dict[str, Any]:
    """Return structural errors, warnings, and compact table statistics."""
    errors: list[str] = []
    warnings: list[str] = []
    missing = sorted(REQUIRED_PREDICTION_COLUMNS.difference(table.columns))
    if missing:
        errors.append(f"missing required columns: {', '.join(missing)}")
        return {
            "valid": False,
            "errors": errors,
            "warnings": warnings,
            "statistics": {"rows": int(len(table))},
        }

    if table.empty:
        errors.append("prediction table is empty")

    clip_ids = table["clip_id"].astype("string")
    if clip_ids.isna().any() or clip_ids.str.strip().eq("").any():
        errors.append("clip_id contains blank values")

    numeric_columns = ["frame_index", "timestamp_s", "label", "score"]
    converted: dict[str, pd.Series] = {}
    for column in numeric_columns:
        converted[column] = pd.to_numeric(table[column], errors="coerce")
        if converted[column].isna().any():
            errors.append(f"{column} contains missing or non-numeric values")
        elif not np.isfinite(converted[column].to_numpy(dtype=float)).all():
            errors.append(f"{column} contains non-finite values")

    if not converted["score"].isna().any():
        outside = ~converted["score"].between(0.0, 1.0)
        if outside.any():
            errors.append(f"score has {int(outside.sum())} values outside [0, 1]")

    if not converted["label"].isna().any():
        labels = set(converted["label"].astype(float).unique().tolist())
        if not labels.issubset({0.0, 1.0}):
            errors.append("label must be binary")

    if not converted["frame_index"].isna().any():
        frame_values = converted["frame_index"].to_numpy(dtype=float)
        if np.any(frame_values < 0) or np.any(frame_values % 1 != 0):
            errors.append("frame_index must contain non-negative integers")

    model = (
        table["model"].astype("string")
        if "model" in table.columns
        else pd.Series("model", index=table.index, dtype="string")
    )
    identity = pd.DataFrame(
        {
            "model": model,
            "split": table["split"].astype("string"),
            "clip_id": clip_ids,
            "frame_index": converted["frame_index"],
        }
    )
    duplicate_count = int(identity.duplicated(keep=False).sum())
    if duplicate_count:
        errors.append(
            f"{duplicate_count} rows duplicate model/split/clip/frame identities"
        )

    order_table = pd.DataFrame(
        {
            "model": model,
            "split": table["split"].astype("string"),
            "clip_id": clip_ids,
            "frame_index": converted["frame_index"],
            "timestamp_s": converted["timestamp_s"],
        }
    ).sort_values(["model", "split", "clip_id", "frame_index"])
    for _, group in order_table.groupby(
        ["model", "split", "clip_id"], dropna=False, sort=False
    ):
        timestamps = group["timestamp_s"].to_numpy(dtype=float)
        if len(timestamps) > 1 and np.any(np.diff(timestamps) < 0):
            errors.append("timestamps decrease within at least one clip")
            break

    if "event_time_s" not in table.columns:
        warnings.append("event_time_s is absent; temporal metrics are unavailable")
    else:
        event_time = pd.to_numeric(table["event_time_s"], errors="coerce")
        positive_clips = table.assign(_event=event_time).groupby(
            ["split", "clip_id"], dropna=False
        )["_event"].apply(lambda values: bool(values.notna().any()))
        if not positive_clips.any():
            warnings.append("event_time_s has no finite event timestamps")

    statistics = {
        "rows": int(len(table)),
        "clips": int(clip_ids.nunique(dropna=True)),
        "models": sorted(model.dropna().unique().tolist()),
        "splits": sorted(table["split"].astype("string").dropna().unique().tolist()),
        "positive_frame_fraction": (
            float(converted["label"].mean())
            if len(table) and not converted["label"].isna().any()
            else None
        ),
    }
    return {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "statistics": statistics,
    }


def load_predictions(path: str | Path, *, strict: bool = True) -> pd.DataFrame:
    """Load and normalize a prediction table."""
    table = read_csv(path)
    report = audit_prediction_table(table)
    if strict and not report["valid"]:
        raise ValueError("; ".join(report["errors"]))
    if not report["valid"]:
        return table

    normalized = table.copy()
    normalized["clip_id"] = normalized["clip_id"].astype(str)
    normalized["split"] = normalized["split"].astype(str)
    normalized["frame_index"] = pd.to_numeric(
        normalized["frame_index"], errors="raise"
    ).astype(np.int64)
    for column in ("timestamp_s", "label", "score"):
        normalized[column] = pd.to_numeric(normalized[column], errors="raise").astype(
            float
        )
    if "event_time_s" in normalized.columns:
        normalized["event_time_s"] = pd.to_numeric(
            normalized["event_time_s"], errors="coerce"
        )
    if "model" not in normalized.columns:
        normalized["model"] = "model"
    else:
        normalized["model"] = normalized["model"].astype(str)
    return normalized.sort_values(
        ["model", "split", "clip_id", "frame_index"]
    ).reset_index(drop=True)


def write_json(payload: Any, path: str | Path) -> Path:
    """Write JSON using an atomic same-directory replacement."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)
    return destination

