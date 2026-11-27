"""Evaluate classification and calibration from exported predictions."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from cora_eval.io import load_predictions, write_json
from cora_eval.metrics import (
    aggregate_video_scores,
    evaluate_scores,
    select_f1_threshold,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate frame- and video-level prediction quality."
    )
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validation-split", default="validation")
    parser.add_argument("--test-split", default="test")
    parser.add_argument("--model", action="append", dest="models")
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--calibration-bins", type=int, default=10)
    return parser.parse_args()


def evaluate_model(
    table,
    *,
    model: str,
    validation_split: str,
    test_split: str,
    fixed_threshold: float | None,
    calibration_bins: int,
) -> dict[str, Any]:
    model_table = table.loc[table["model"] == model]
    validation = model_table.loc[model_table["split"] == validation_split]
    test = model_table.loc[model_table["split"] == test_split]
    if validation.empty or test.empty:
        raise ValueError(
            f"{model}: both {validation_split!r} and {test_split!r} are required"
        )
    if fixed_threshold is None:
        threshold, validation_f1 = select_f1_threshold(
            validation["label"], validation["score"]
        )
        selection = {
            "source": "validation maximum F1",
            "validation_f1": validation_f1,
        }
    else:
        if not 0.0 <= fixed_threshold <= 1.0:
            raise ValueError("threshold must lie in [0, 1]")
        threshold = float(fixed_threshold)
        selection = {"source": "fixed command-line threshold"}

    validation_video = aggregate_video_scores(validation)
    test_video = aggregate_video_scores(test)
    return {
        "threshold": threshold,
        "threshold_selection": selection,
        "validation": {
            "frame": evaluate_scores(
                validation["label"],
                validation["score"],
                threshold=threshold,
                calibration_bins=calibration_bins,
            ),
            "video": evaluate_scores(
                validation_video["label"],
                validation_video["score"],
                threshold=threshold,
                calibration_bins=calibration_bins,
            ),
        },
        "test": {
            "frame": evaluate_scores(
                test["label"],
                test["score"],
                threshold=threshold,
                calibration_bins=calibration_bins,
            ),
            "video": evaluate_scores(
                test_video["label"],
                test_video["score"],
                threshold=threshold,
                calibration_bins=calibration_bins,
            ),
        },
    }


def main() -> None:
    args = parse_args()
    table = load_predictions(args.predictions)
    models = args.models or sorted(table["model"].unique().tolist())
    result = {
        "protocol": (
            "threshold selected on validation and frozen before test; "
            "video score is maximum frame probability"
        ),
        "models": {
            model: evaluate_model(
                table,
                model=model,
                validation_split=args.validation_split,
                test_split=args.test_split,
                fixed_threshold=args.threshold,
                calibration_bins=args.calibration_bins,
            )
            for model in models
        },
    }
    output = args.output or args.predictions.with_name(
        args.predictions.stem + "_evaluation.json"
    )
    write_json(result, output)
    print(output)


if __name__ == "__main__":
    main()

