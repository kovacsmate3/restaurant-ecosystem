"""Find tipping points in a grid of averaged simulation outcomes.

The sweep is a grid over two settings. A *line* is the set of grid cells that
share one value of one setting (say num-customers = 50), ordered by the other
setting (softmax-variance). Along each line we look at the change in the mean
outcome between neighbouring cells.

A line has a tipping point when its largest change between neighbours

1. is more than half of the line's whole range (highest mean minus lowest
   mean), so most of the change along the line happens in one step; and
2. is clearly larger than run-to-run noise: Welch's t-test between the two
   cells, using their means, standard deviations and run counts, gives a
   p-value below ``alpha`` after a Bonferroni correction for every
   neighbouring pair in the grid in that direction.

The spacing between grid values is not used, so uneven grids (1, 10, 20, ...)
are handled, and a tipping point can only be placed between two neighbouring
grid values.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05
MIN_SHARE = 0.5


def welch_p_value(mean1: float, sd1: float, n1: float, mean2: float, sd2: float, n2: float) -> float:
    """Two-sided p-value of Welch's t-test from summary statistics."""
    if n1 < 2 or n2 < 2 or not (np.isfinite(sd1) and np.isfinite(sd2)):
        return float("nan")
    v1, v2 = sd1 ** 2 / n1, sd2 ** 2 / n2
    difference = mean2 - mean1
    if v1 + v2 == 0:
        # Every run in both cells gave the same value: any difference is exact.
        return 0.0 if difference != 0 else 1.0
    t = difference / math.sqrt(v1 + v2)
    df = (v1 + v2) ** 2 / (v1 ** 2 / (n1 - 1) + v2 ** 2 / (n2 - 1))
    return float(2 * stats.t.sf(abs(t), df))


def largest_steps(summary: pd.DataFrame, outcome: str, along: str, across: str) -> pd.DataFrame:
    """The largest change between neighbouring cells on every line.

    ``summary`` needs the columns ``along``, ``across`` and, for the outcome,
    ``<outcome>_mean``, ``<outcome>_std`` and ``<outcome>_n``.
    """
    mean, sd, n = (f"{outcome}_{s}" for s in ("mean", "std", "n"))
    rows = []
    for across_value, line in summary.groupby(across, sort=True):
        line = line.sort_values(along, kind="mergesort")
        if len(line) < 2:
            continue
        m = line[mean].to_numpy(dtype=float)
        s = line[sd].to_numpy(dtype=float)
        k = line[n].to_numpy(dtype=float)
        x = line[along].to_numpy(dtype=float)
        changes = np.diff(m)
        i = int(np.argmax(np.abs(changes)))  # first one wins a tie
        line_range = float(m.max() - m.min())
        rows.append({
            "outcome": outcome,
            "along": along,
            "across": across,
            "across_value": float(across_value),
            "from": float(x[i]),
            "to": float(x[i + 1]),
            "mean_before": float(m[i]),
            "mean_after": float(m[i + 1]),
            "change": float(changes[i]),
            "line_range": line_range,
            "share_of_range": abs(changes[i]) / line_range if line_range > 0 else 0.0,
            "p_value": welch_p_value(m[i], s[i], k[i], m[i + 1], s[i + 1], k[i + 1]),
            "pairs_on_line": len(m) - 1,
        })
    return pd.DataFrame(rows)


def find_tipping_points(
    summary: pd.DataFrame,
    outcome: str,
    along: str,
    across: str,
    alpha: float = ALPHA,
    min_share: float = MIN_SHARE,
) -> pd.DataFrame:
    """Apply the two tests above to the largest step on every line."""
    steps = largest_steps(summary, outcome, along, across)
    if steps.empty:
        return steps.assign(p_adjusted=[], tipping_point=[])
    pairs_tested = int(steps["pairs_on_line"].sum())
    steps["p_adjusted"] = (steps["p_value"] * pairs_tested).clip(upper=1.0)
    steps["tipping_point"] = (steps["p_adjusted"] < alpha) & (steps["share_of_range"] > min_share)
    return steps


def describe(tipping: pd.DataFrame) -> Dict[str, object]:
    """Count lines with a tipping point and where they sit."""
    found = tipping[tipping["tipping_point"]]
    places: Counter[Tuple[float, float]] = Counter(zip(found["from"], found["to"]))
    largest_places: Counter[Tuple[float, float]] = Counter(zip(tipping["from"], tipping["to"]))
    return {
        "lines": int(len(tipping)),
        "lines_with_tipping_point": int(len(found)),
        "tipping_point_places": dict(places.most_common()),
        "largest_step_places": dict(largest_places.most_common()),
    }
