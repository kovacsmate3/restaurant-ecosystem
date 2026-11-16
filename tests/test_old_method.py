"""Why the 2025 tipping-point estimate was replaced.

The coursework script marked the cell with the steepest slope of the mean
surface as the tipping point. On the sweep data that is always the corner cell
(1 customer, softmax-variance 0), for both outcomes. This test keeps that
result checkable; the method itself is not used anywhere else.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from analysis import sweep

DATA = Path(__file__).resolve().parent.parent / "data" / "sweep-2025"


def old_gradient_tipping_point(summary: pd.DataFrame, outcome: str):
    """The 2025 heuristic: largest gradient magnitude, measured in grid steps."""
    grid = summary.pivot(index=sweep.VARIANCE, columns=sweep.CUSTOMERS, values=f"{outcome}_mean")
    dy, dx = np.gradient(grid.to_numpy(float))
    j, i = np.unravel_index(np.nanargmax(np.sqrt(dx ** 2 + dy ** 2)), dx.shape)
    return float(grid.columns[i]), float(grid.index[j])


def test_old_method_lands_on_the_corner():
    summary = pd.read_csv(DATA / "summary.csv")
    for outcome in sweep.OUTCOMES:
        assert old_gradient_tipping_point(summary, outcome) == (1.0, 0.0)
