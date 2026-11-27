"""Evaluate exported response predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from cora_eval.io import write_json
from cora_eval.response_fidelity import evaluate_response_fidelity


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate response-prediction fidelity."
    )
    parser.add_argument("responses", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validation-split", default="validation")
    parser.add_argument("--test-split", default="test")
    parser.add_argument("--group-column", default="group")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    table = pd.read_csv(args.responses)
    result = evaluate_response_fidelity(
        table,
        validation_split=args.validation_split,
        test_split=args.test_split,
        group_column=args.group_column,
    )
    output = args.output or args.responses.with_name(
        args.responses.stem + "_evaluation.json"
    )
    write_json(result, output)
    print(output)


if __name__ == "__main__":
    main()

