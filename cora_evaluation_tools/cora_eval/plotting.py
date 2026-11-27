"""Vector risk-timeline plotting for exported predictions."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


DEFAULT_COLORS = [
    "#4C78A8",
    "#9D9D9D",
    "#59A14F",
    "#B23A70",
    "#F28E2B",
    "#76B7B2",
]


def plot_risk_timeline(
    table: pd.DataFrame,
    *,
    clip_id: str,
    output: str | Path,
    highlight_model: str | None = None,
    threshold: float | None = None,
    title: str | None = None,
    annotation_rows: Iterable[tuple[float, str]] = (),
) -> Path:
    """Plot one clip's model scores and optional event annotations."""
    required = {"clip_id", "timestamp_s", "score", "model"}
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(f"missing columns: {', '.join(sorted(missing))}")
    clip = table.loc[table["clip_id"].astype(str) == str(clip_id)].copy()
    if clip.empty:
        raise ValueError(f"clip not found: {clip_id}")

    destination = Path(output)
    if destination.suffix.lower() not in {".svg", ".pdf"}:
        raise ValueError("output must use an editable .svg or .pdf format")
    destination.parent.mkdir(parents=True, exist_ok=True)

    models = clip["model"].drop_duplicates().astype(str).tolist()
    fig, axis = plt.subplots(figsize=(8.4, 3.4), constrained_layout=True)
    for index, model in enumerate(models):
        rows = clip.loc[clip["model"].astype(str) == model].sort_values(
            "timestamp_s"
        )
        highlighted = highlight_model is not None and model == highlight_model
        axis.plot(
            rows["timestamp_s"],
            rows["score"],
            label=model,
            color=DEFAULT_COLORS[index % len(DEFAULT_COLORS)],
            linewidth=2.6 if highlighted else 1.5,
            alpha=1.0 if highlighted else 0.65,
            zorder=3 if highlighted else 2,
        )

    if threshold is not None:
        axis.axhline(
            threshold,
            color="#555555",
            linestyle="--",
            linewidth=1.0,
            label=f"threshold {threshold:.2f}",
        )

    if "event_time_s" in clip.columns:
        finite_events = pd.to_numeric(
            clip["event_time_s"], errors="coerce"
        ).dropna()
        if not finite_events.empty:
            event_time = float(finite_events.iloc[0])
            axis.axvline(
                event_time,
                color="#C23B22",
                linestyle="-",
                linewidth=1.2,
                label="event",
            )

    for timestamp, label in annotation_rows:
        axis.scatter(
            [float(timestamp)],
            [1.02],
            marker="*",
            s=52,
            color="#C23B22",
            clip_on=False,
            zorder=5,
        )
        axis.annotate(
            str(label),
            xy=(float(timestamp), 1.02),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    axis.set_ylim(0.0, 1.0)
    axis.set_xlabel("Time (s)")
    axis.set_ylabel("Risk score")
    axis.set_title(title or f"Risk timeline: {clip_id}", fontsize=11)
    axis.grid(axis="y", color="#E5E5E5", linewidth=0.8)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.legend(
        loc="upper left",
        bbox_to_anchor=(0.0, 1.0),
        frameon=False,
        ncol=min(3, max(1, len(models))),
        fontsize=8,
    )
    fig.savefig(destination, bbox_inches="tight")
    plt.close(fig)
    return destination

