"""Evaluate FAR-constrained DLT from exported predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

from cora_eval.io import load_predictions, write_json
from cora_eval.temporal import evaluate_far_constrained_dlt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate validation-calibrated FAR and detection lead time."
    )
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validation-split", default="validation")
    parser.add_argument("--test-split", default="test")
    parser.add_argument("--model", action="append", dest="models")
    parser.add_argument(
        "--target-far",
        type=float,
        nargs="+",
        default=[0.01],
    )
    parser.add_argument("--minimum-lead-s", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    table = load_predictions(args.predictions)
    models = args.models or sorted(table["model"].unique().tolist())
    results = {"models": {}}
    for model in models:
        model_table = table.loc[table["model"] == model]
        validation = model_table.loc[
            model_table["split"] == args.validation_split
        ]
        test = model_table.loc[model_table["split"] == args.test_split]
        if validation.empty or test.empty:
            raise ValueError(f"{model}: validation and test rows are required")
        results["models"][model] = evaluate_far_constrained_dlt(
            validation,
            test,
            target_fars=args.target_far,
            minimum_lead_s=args.minimum_lead_s,
        )
    output = args.output or args.predictions.with_name(
        args.predictions.stem + "_temporal.json"
    )
    write_json(results, output)
    print(output)


if __name__ == "__main__":
    main()

