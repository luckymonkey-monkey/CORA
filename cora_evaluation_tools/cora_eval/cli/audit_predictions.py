"""Audit an exported prediction table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from cora_eval.io import audit_prediction_table, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit a frame-level prediction CSV."
    )
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    table = pd.read_csv(args.predictions)
    report = audit_prediction_table(table)
    if args.output:
        write_json(report, args.output)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

