"""Compare two aligned prediction tables with a paired clip bootstrap."""

from __future__ import annotations

import argparse
from pathlib import Path

from cora_eval.bootstrap import paired_cluster_bootstrap
from cora_eval.io import load_predictions, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a paired clip bootstrap for two prediction exports."
    )
    parser.add_argument("control", type=Path)
    parser.add_argument("method", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--control-model")
    parser.add_argument("--method-model")
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["average_precision", "roc_auc", "brier"],
    )
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _select(table, split: str, model: str | None, role: str):
    selected = table.loc[table["split"] == split]
    if model is not None:
        selected = selected.loc[selected["model"] == model]
    elif selected["model"].nunique() != 1:
        raise ValueError(f"{role} table contains multiple models; select one")
    if selected.empty:
        raise ValueError(f"{role} selection is empty")
    return selected


def main() -> None:
    args = parse_args()
    control = _select(
        load_predictions(args.control),
        args.split,
        args.control_model,
        "control",
    )
    method = _select(
        load_predictions(args.method),
        args.split,
        args.method_model,
        "method",
    )
    result = paired_cluster_bootstrap(
        control,
        method,
        metrics=args.metrics,
        iterations=args.iterations,
        seed=args.seed,
    )
    write_json(result, args.output)
    print(args.output)


if __name__ == "__main__":
    main()

