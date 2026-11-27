"""Create an editable risk-timeline figure."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from cora_eval.io import load_predictions
from cora_eval.plotting import plot_risk_timeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot model risk scores for one clip."
    )
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--clip-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split")
    parser.add_argument("--highlight-model")
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--title")
    parser.add_argument("--annotations", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    table = load_predictions(args.predictions)
    if args.split:
        table = table.loc[table["split"] == args.split]
    annotations: list[tuple[float, str]] = []
    if args.annotations:
        annotation_table = pd.read_csv(args.annotations)
        required = {"timestamp_s", "label"}
        missing = required.difference(annotation_table.columns)
        if missing:
            raise ValueError(
                f"annotation file is missing: {', '.join(sorted(missing))}"
            )
        annotations = list(
            annotation_table[["timestamp_s", "label"]].itertuples(
                index=False, name=None
            )
        )
    output = plot_risk_timeline(
        table,
        clip_id=args.clip_id,
        output=args.output,
        highlight_model=args.highlight_model,
        threshold=args.threshold,
        title=args.title,
        annotation_rows=annotations,
    )
    print(output)


if __name__ == "__main__":
    main()

