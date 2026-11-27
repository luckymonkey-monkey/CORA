"""Evaluate paired interventions and optional 2-by-2 interactions."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from cora_eval.counterfactual import (
    factorial_interaction,
    paired_intervention_summary,
)
from cora_eval.io import write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize paired counterfactual prediction changes."
    )
    parser.add_argument("counterfactuals", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reference-condition", default="original")
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-factorial", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    table = pd.read_csv(args.counterfactuals)
    result = {
        "paired_interventions": paired_intervention_summary(
            table,
            reference_condition=args.reference_condition,
            iterations=args.iterations,
            seed=args.seed,
        )
    }
    factorial_columns = {"road_demand", "response_adequate", "outcome"}
    if not args.skip_factorial and factorial_columns.issubset(table.columns):
        result["factorial_interaction"] = factorial_interaction(
            table,
            iterations=args.iterations,
            seed=args.seed,
        )
    output = args.output or args.counterfactuals.with_name(
        args.counterfactuals.stem + "_evaluation.json"
    )
    write_json(result, output)
    print(output)


if __name__ == "__main__":
    main()

