"""Figures for the README."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from analysis import sweep  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRIDLINE = "#e1e0d9"
AXIS = "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
MARK = "#eb6834"
BLUE_RAMP = LinearSegmentedColormap.from_list("blue_ramp", [
    "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
    "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b",
])

TITLES = {
    sweep.TOP_SHARE: "Share of cash held by the richest open restaurant",
    sweep.GINI: "Gini coefficient of the cash held by open restaurants",
}


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "text.color": INK,
        "axes.labelcolor": INK_SECONDARY,
        "axes.edgecolor": AXIS,
        "axes.titlecolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK_SECONDARY,
        "ytick.labelcolor": INK_SECONDARY,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "legend.frameon": False,
    })


def heatmap(
    summary: pd.DataFrame,
    outcome: str,
    path: Path,
    settings_change: Optional[Tuple[float, float]] = None,
    tipping: Optional[pd.DataFrame] = None,
    tipping_source: Optional[str] = None,
) -> None:
    """Mean outcome per grid cell, on evenly spaced cells labelled with the real values.

    The customer counts are uneven (1, 10, 20, ...), so cells are drawn by
    position and labelled with the actual value. ``settings_change`` draws a
    dashed line between two customer counts; ``tipping`` marks the steps that
    :func:`analysis.tipping.find_tipping_points` flagged, and
    ``tipping_source`` names the file they come from in the legend.
    """
    _style()
    grid = summary.pivot(index=sweep.VARIANCE, columns=sweep.CUSTOMERS, values=f"{outcome}_mean").sort_index()
    customers = list(grid.columns)
    variances = list(grid.index)

    fig, ax = plt.subplots(figsize=(10, 5.2), layout="constrained")
    mesh = ax.pcolormesh(
        np.arange(len(customers) + 1) - 0.5,
        np.arange(len(variances) + 1) - 0.5,
        grid.to_numpy(),
        cmap=BLUE_RAMP, vmin=0, vmax=1,
        edgecolors=SURFACE, linewidth=1,
    )
    colourbar = fig.colorbar(mesh, ax=ax, pad=0.01, fraction=0.04)
    colourbar.set_label("mean of 20 runs, at the last recorded tick")
    colourbar.outline.set_visible(False)

    ax.set_xticks(range(len(customers)), [f"{c:g}" for c in customers], fontsize=8)
    ax.set_yticks(range(len(variances)), [f"{v:g}" for v in variances], fontsize=8)
    ax.set_xlabel("num-customers")
    ax.set_ylabel("softmax-variance (inequality of starting money)")
    ax.set_title(TITLES.get(outcome, outcome))
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)

    handles = []
    if settings_change is not None:
        x = customers.index(settings_change[0]) + 0.5
        ax.axvline(x, color=INK, linestyle=(0, (4, 3)), linewidth=1.5)
        handles.append(Line2D([], [], color=INK, linestyle=(0, (4, 3)), linewidth=1.5,
                              label=f"fixed settings differ on each side "
                                    f"({settings_change[0]:g} | {settings_change[1]:g} customers)"))

    if tipping is not None and tipping["tipping_point"].any():
        for row in tipping[tipping["tipping_point"]].itertuples():
            if row.along == sweep.VARIANCE:
                col = customers.index(row.across_value)
                y = variances.index(row.to) - 0.5
                ax.plot([col - 0.45, col + 0.45], [y, y], color=MARK, linewidth=3, solid_capstyle="round")
            else:
                r = variances.index(row.across_value)
                x = customers.index(row.to) - 0.5
                ax.plot([x, x], [r - 0.45, r + 0.45], color=MARK, linewidth=3, solid_capstyle="round")
        label = "tipping step found by the detector"
        if tipping_source:
            label += f" ({tipping_source})"
        handles.append(Line2D([], [], color=MARK, linewidth=3, label=label))

    if handles:
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1, fontsize=9)

    fig.savefig(path, dpi=150)
    plt.close(fig)


def time_series(series: pd.DataFrame, path: Path) -> None:
    """Top-restaurant share and open restaurants over time for a few example runs."""
    _style()
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(10, 6), sharex=True, layout="constrained", height_ratios=[3, 2],
    )
    runs = (
        series.groupby("run")[[sweep.VARIANCE, sweep.CUSTOMERS]].first()
        .sort_values(sweep.VARIANCE)
    )
    for colour, (run, row) in zip(SERIES, runs.iterrows()):
        one = series[series["run"] == run]
        label = f"softmax-variance {row[sweep.VARIANCE]:g} (run {run})"
        top.step(one["step"], one[sweep.TOP_SHARE], where="post", color=colour, linewidth=2, label=label)
        bottom.step(one["step"], one[sweep.SURVIVORS], where="post", color=colour, linewidth=2, label=label)
        top.plot(one["step"].iloc[-1], one[sweep.TOP_SHARE].iloc[-1], "o", color=colour,
                 markersize=8, markeredgecolor=SURFACE, markeredgewidth=2)

    customers = runs[sweep.CUSTOMERS].unique()
    title_customers = f"{customers[0]:g} customers" if len(customers) == 1 else "example runs"
    top.set_title(f"One typical run per softmax-variance value, {title_customers}")
    top.set_ylabel("top-restaurant-share")
    top.set_ylim(0, 1)
    bottom.set_ylabel("open restaurants")
    bottom.set_ylim(0, 6.5)
    bottom.set_yticks(range(0, 7))
    # Runs last from a few ticks to 10,000: linear up to 10, logarithmic beyond.
    bottom.set_xscale("symlog", linthresh=10, linscale=0.5)
    bottom.set_xlim(0, max(10, series["step"].max()) * 1.15)
    ticks = [t for t in (0, 10, 100, 1000, 10000) if t <= series["step"].max() * 1.15]
    bottom.set_xticks(ticks, [f"{t:,}" for t in ticks])
    bottom.set_xlabel("tick (logarithmic above 10; dot = last recorded tick of the run)")
    for ax in (top, bottom):
        ax.grid(axis="y", color=GRIDLINE, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
    top.legend(loc="lower right", fontsize=9)
    fig.savefig(path, dpi=150)
    plt.close(fig)
