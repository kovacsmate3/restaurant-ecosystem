"""The numbers quoted in the README, checked against the files in data/."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis import sweep, tipping
from analysis.analyse import DIRECTIONS

DATA = Path(__file__).resolve().parent.parent / "data" / "sweep-2025"


@pytest.fixture(scope="module")
def runs():
    return pd.read_csv(DATA / "runs.csv")


@pytest.fixture(scope="module")
def summary():
    return pd.read_csv(DATA / "summary.csv")


@pytest.fixture(scope="module")
def tipping_points():
    return pd.read_csv(DATA / "tipping_points.csv")


def test_grid_that_ran(runs):
    assert len(runs) == 5720
    assert runs["run"].is_unique
    assert sorted(runs[sweep.CUSTOMERS].unique()) == [1] + list(range(10, 251, 10))
    assert sorted(runs[sweep.VARIANCE].unique()) == list(range(0, 21, 2))
    cells = runs.groupby([sweep.CUSTOMERS, sweep.VARIANCE]).size()
    assert len(cells) == 286
    assert (cells == 20).all()
    assert runs[sweep.FINAL_STEP].max() == 10000


def test_world_was_128_by_128():
    lines = (DATA / "raw_header.csv").read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith('"BehaviorSpace results (NetLogo 7.0.0)"')
    assert lines[-1] == '"-64","63","-64","63"'


def test_summary_matches_runs(runs, summary):
    rebuilt = sweep.summarise(runs)
    assert list(rebuilt.columns) == list(summary.columns)
    np.testing.assert_allclose(rebuilt.to_numpy(float), summary.to_numpy(float), rtol=0, atol=1e-12)


def test_tipping_table_matches_summary(summary, tipping_points):
    rebuilt = pd.concat(
        [tipping.find_tipping_points(summary, o, a, c) for o in sweep.OUTCOMES for a, c in DIRECTIONS],
        ignore_index=True,
    )
    pd.testing.assert_frame_equal(rebuilt, tipping_points, check_dtype=False, atol=1e-12)


def test_settings_change_between_110_and_120_customers(runs):
    assert sweep.settings_change(runs) == (110.0, 120.0)
    first = runs[runs[sweep.CUSTOMERS] <= 110]
    second = runs[runs[sweep.CUSTOMERS] >= 120]
    assert (first["run"].min(), first["run"].max()) == (1, 2640)
    assert (second["run"].min(), second["run"].max()) == (2641, 5720)

    equal_first = first[first[sweep.VARIANCE] == 0]
    equal_second = second[second[sweep.VARIANCE] == 0]
    assert len(equal_first) == 240 and (equal_first[sweep.INFLUENCERS_AT_STEP_1] == 0).all()
    assert len(equal_second) == 280 and (equal_second[sweep.INFLUENCERS_AT_STEP_1] == 6).all()
    assert (equal_second[sweep.FINAL_STEP] == 72).all()
    assert (equal_second[sweep.SURVIVORS] == 6).all()
    assert np.allclose(equal_second[sweep.TOP_SHARE], 1 / 6)
    assert (equal_second[sweep.GINI] == 0).all()


def test_run_lengths(runs):
    first = runs[runs[sweep.CUSTOMERS] <= 110]
    second = runs[runs[sweep.CUSTOMERS] >= 120]
    assert first[sweep.FINAL_STEP].median() == 576
    assert second[sweep.FINAL_STEP].median() == 72
    assert second[sweep.FINAL_STEP].max() == 288
    # No customer can reach a restaurant before about tick 150 on the 128 x 128 map.
    assert (second[sweep.FINAL_STEP] < 150).sum() == 3064
    full = runs[runs[sweep.FINAL_STEP] == 10000]
    assert len(full) == 325
    assert sorted(full[sweep.CUSTOMERS].unique()) == [70, 80, 90, 100, 110]


def test_tipping_points_found(tipping_points):
    def lines(outcome, along):
        table = tipping_points[(tipping_points["outcome"] == outcome) & (tipping_points["along"] == along)]
        found = table[table["tipping_point"]]
        return len(table), len(found), set(zip(found["from"], found["to"])), table

    total, found, places, table = lines(sweep.TOP_SHARE, sweep.VARIANCE)
    assert (total, found, places) == (26, 10, {(0.0, 2.0)})
    assert (table["from"] == 0).sum() == 22  # largest step is 0 -> 2 on 22 of 26 lines

    total, found, places, table = lines(sweep.GINI, sweep.VARIANCE)
    assert (total, found, places) == (26, 12, {(0.0, 2.0)})
    assert (table["from"] == 0).sum() == 19

    total, found, places, _ = lines(sweep.TOP_SHARE, sweep.CUSTOMERS)
    assert (total, found, places) == (11, 1, {(110.0, 120.0)})

    total, found, places, _ = lines(sweep.GINI, sweep.CUSTOMERS)
    assert (total, found) == (11, 0)


def test_no_tipping_point_near_variance_5_to_7(tipping_points):
    along_variance = tipping_points[tipping_points["along"] == sweep.VARIANCE]
    found = along_variance[along_variance["tipping_point"]]
    assert not ((found["from"] >= 4) & (found["to"] <= 8)).any()


def test_time_series_examples(runs):
    series = pd.read_csv(DATA / "time_series_examples.csv")
    expected = sweep.choose_example_runs(runs, 100)
    assert sorted(series["run"].unique()) == sorted(expected)
    last = series.groupby("run").tail(1).set_index("run")
    per_run = runs.set_index("run").loc[expected]
    assert (last["step"] == per_run[sweep.FINAL_STEP]).all()
    np.testing.assert_allclose(last[sweep.TOP_SHARE], per_run[sweep.TOP_SHARE])
