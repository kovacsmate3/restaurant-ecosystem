import math

import pandas as pd
import pytest

from analysis import sweep

HEADER = (
    '"BehaviorSpace results (NetLogo 7.0.0)","Table version 2.0"\n'
    '"model.nlogox"\n"experiment"\n"01/01/2025 00:00:00:000 +0100"\n'
    '"min-pxcor","max-pxcor","min-pycor","max-pycor"\n"-64","63","-64","63"\n'
    '"[run number]","num-customers","softmax-variance","[step]",'
    '"top-restaurant-share","gini-income","surviving-restaurants","active-influencers"\n'
)
# Rows from parallel runs arrive interleaved and out of order.
ROWS = [
    (2, 10, 4, 0, 0.5, 0.4, 6, 0),
    (1, 10, 0, 0, 1 / 6, 0.0, 6, 0),
    (2, 10, 4, 1, 0.6, 0.45, 5, 2),
    (1, 10, 0, 2, 0.3, 0.1, 4, 1),
    (1, 10, 0, 1, 0.2, 0.05, 6, 0),
    (3, 20, 0, 0, 1 / 6, 0.0, 6, 0),
]


@pytest.fixture
def raw_csv(tmp_path):
    path = tmp_path / "experiment.csv"
    lines = [",".join(f'"{v}"' for v in row) for row in ROWS]
    path.write_text(HEADER + "\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_header_line(raw_csv):
    assert sweep.find_header_line(raw_csv) == 6


def test_per_run_table(raw_csv):
    runs = sweep.per_run_table(sweep.read_behaviorspace(raw_csv)).set_index("run")
    assert list(runs.index) == [1, 2, 3]
    assert runs.loc[1, sweep.FINAL_STEP] == 2
    assert runs.loc[1, sweep.TOP_SHARE] == pytest.approx(0.3)
    assert runs.loc[1, sweep.SURVIVORS] == 4
    assert runs.loc[1, sweep.TOP_SHARE_AT_START] == pytest.approx(1 / 6)
    assert runs.loc[1, sweep.INFLUENCERS_AT_STEP_1] == 0
    assert runs.loc[1, sweep.MAX_INFLUENCERS] == 1
    assert runs.loc[2, sweep.INFLUENCERS_AT_STEP_1] == 2
    # Run 3 stopped on its first tick, so it has no step-1 row.
    assert runs.loc[3, sweep.FINAL_STEP] == 0
    assert math.isnan(runs.loc[3, sweep.INFLUENCERS_AT_STEP_1])


def test_per_run_table_needs_all_columns(raw_csv):
    raw = sweep.read_behaviorspace(raw_csv).drop(columns=[sweep.GINI])
    with pytest.raises(KeyError):
        sweep.per_run_table(raw)


def make_runs(rows):
    return pd.DataFrame(rows, columns=["run", sweep.CUSTOMERS, sweep.VARIANCE, sweep.TOP_SHARE, sweep.GINI])


def test_summarise():
    runs = make_runs([(1, 10, 0, 0.2, 0.1), (2, 10, 0, 0.4, 0.3), (3, 10, 2, 0.9, 0.5)])
    summary = sweep.summarise(runs).set_index([sweep.CUSTOMERS, sweep.VARIANCE])
    cell = summary.loc[(10, 0)]
    assert cell[f"{sweep.TOP_SHARE}_mean"] == pytest.approx(0.3)
    assert cell[f"{sweep.TOP_SHARE}_std"] == pytest.approx(0.1414213562)
    assert cell[f"{sweep.TOP_SHARE}_n"] == 2
    assert cell[f"{sweep.TOP_SHARE}_ci95"] == pytest.approx(1.96 * 0.1414213562 / math.sqrt(2))
    assert math.isnan(summary.loc[(10, 2), f"{sweep.GINI}_ci95"])


def hiring_runs(hired_by_customers):
    rows = []
    for i, (customers, hired) in enumerate(hired_by_customers):
        rows.append({"run": i, sweep.CUSTOMERS: customers, sweep.VARIANCE: 0,
                     sweep.INFLUENCERS_AT_STEP_1: 6 if hired else 0})
    return pd.DataFrame(rows)


def test_settings_change_found():
    runs = hiring_runs([(1, False), (1, False), (10, False), (20, True), (30, True)])
    assert sweep.settings_change(runs) == (10.0, 20.0)


def test_settings_change_absent_or_unclear():
    assert sweep.settings_change(hiring_runs([(1, True), (10, True)])) is None
    assert sweep.settings_change(hiring_runs([(1, True), (1, False), (10, True)])) is None
    assert sweep.settings_change(hiring_runs([(1, False), (10, True), (20, False)])) is None


def test_choose_example_runs():
    runs = make_runs([
        (1, 100, 0, 0.1, 0), (2, 100, 0, 0.5, 0), (3, 100, 0, 0.9, 0),
        (4, 100, 10, 0.25, 0), (5, 100, 10, 0.75, 0),
        (6, 50, 0, 0.5, 0),
    ])
    # Medians: 0.5 at variance 0 (run 2); 0.5 at variance 10, a tie between runs 4 and 5.
    assert sweep.choose_example_runs(runs, 100, variances=(0, 10)) == [2, 4]
    with pytest.raises(ValueError):
        sweep.choose_example_runs(runs, 100, variances=(20,))
