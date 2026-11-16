import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from analysis.tipping import describe, find_tipping_points, largest_steps, welch_p_value

OUT = "y"


def grid(means_by_line, along_values, sd=0.05, n=20):
    """Summary table with one line per key of ``means_by_line``."""
    rows = []
    for across_value, means in means_by_line.items():
        for x, m in zip(along_values, means):
            rows.append({"a": x, "b": across_value, f"{OUT}_mean": m, f"{OUT}_std": sd, f"{OUT}_n": n})
    return pd.DataFrame(rows)


def test_welch_matches_scipy():
    expected = stats.ttest_ind_from_stats(0.2, 0.05, 20, 0.3, 0.08, 20, equal_var=False).pvalue
    assert welch_p_value(0.2, 0.05, 20, 0.3, 0.08, 20) == pytest.approx(expected)


def test_welch_with_no_spread():
    assert welch_p_value(0.5, 0.0, 20, 0.6, 0.0, 20) == 0.0
    assert welch_p_value(0.5, 0.0, 20, 0.5, 0.0, 20) == 1.0
    assert math.isnan(welch_p_value(0.5, 0.1, 1, 0.6, 0.1, 20))


def test_step_is_found_and_located_on_uneven_grid():
    along = [1, 10, 20, 30, 40, 50]
    summary = grid({0: [0.20, 0.21, 0.22, 0.80, 0.81, 0.82]}, along)
    table = find_tipping_points(summary, OUT, along="a", across="b")
    row = table.iloc[0]
    assert (row["from"], row["to"]) == (20, 30)
    assert row["change"] == pytest.approx(0.58)
    assert row["share_of_range"] == pytest.approx(0.58 / 0.62)
    assert bool(row["tipping_point"])


def test_steady_ramp_is_not_a_tipping_point():
    along = list(range(0, 22, 2))
    summary = grid({0: np.linspace(0.1, 0.9, len(along))}, along, sd=0.01)
    row = find_tipping_points(summary, OUT, along="a", across="b").iloc[0]
    assert row["share_of_range"] == pytest.approx(0.1)
    assert not bool(row["tipping_point"])


def test_noise_is_not_a_tipping_point():
    # One step carries most of the range, but the cells are too noisy to tell apart.
    along = [0, 2, 4, 6]
    summary = grid({0: [0.50, 0.51, 0.56, 0.57]}, along, sd=0.2)
    row = find_tipping_points(summary, OUT, along="a", across="b").iloc[0]
    assert row["share_of_range"] > 0.5
    assert not bool(row["tipping_point"])


def test_bonferroni_counts_every_pair_in_the_grid():
    along = [0, 1, 2]
    summary = grid({0: [0.0, 0.0, 0.1], 1: [0.0, 0.0, 0.0]}, along, sd=0.1)
    table = find_tipping_points(summary, OUT, along="a", across="b")
    p = table.set_index("across_value").loc[0, "p_value"]
    assert table.set_index("across_value").loc[0, "p_adjusted"] == pytest.approx(min(1.0, 4 * p))


def test_flat_line_has_no_tipping_point():
    summary = grid({0: [0.3, 0.3, 0.3]}, [0, 1, 2], sd=0.0)
    row = find_tipping_points(summary, OUT, along="a", across="b").iloc[0]
    assert row["share_of_range"] == 0.0
    assert not bool(row["tipping_point"])


def test_largest_steps_one_row_per_line_and_falling_steps():
    summary = grid({5: [0.9, 0.2, 0.1], 7: [0.1, 0.1, 0.6]}, [0, 1, 2])
    steps = largest_steps(summary, OUT, along="a", across="b").set_index("across_value")
    assert list(steps.index) == [5, 7]
    assert (steps.loc[5, "from"], steps.loc[5, "to"], steps.loc[5, "change"]) == (0, 1, pytest.approx(-0.7))
    assert (steps.loc[7, "from"], steps.loc[7, "to"]) == (1, 2)


def test_describe_counts_places():
    # The third line rises in two equal steps: the first wins the tie, and a
    # step of exactly half the range is not "more than half".
    summary = grid({0: [0.1, 0.9, 0.9], 1: [0.1, 0.9, 0.95], 2: [0.0, 0.25, 0.5]}, [0, 1, 2], sd=0.01)
    info = describe(find_tipping_points(summary, OUT, along="a", across="b"))
    assert info["lines"] == 3
    assert info["lines_with_tipping_point"] == 2
    assert info["tipping_point_places"] == {(0.0, 1.0): 2}
    assert info["largest_step_places"] == {(0.0, 1.0): 3}
