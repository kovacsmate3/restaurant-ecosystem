"""Turn BehaviorSpace output into per-run and per-setting tables.

BehaviorSpace writes one row per run per tick. Everything else in this package
works on two much smaller tables:

* the per-run table: one row per run, holding the swept settings, the tick the
  run stopped at and the outcome values at that tick;
* the summary: one row per pair of swept settings, with the mean, standard
  deviation, count and 95 % confidence half-width of each outcome over the
  repeated runs.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

RUN = "[run number]"
STEP = "[step]"
CUSTOMERS = "num-customers"
VARIANCE = "softmax-variance"
TOP_SHARE = "top-restaurant-share"
GINI = "gini-income"
SURVIVORS = "surviving-restaurants"
INFLUENCERS = "active-influencers"
OUTCOMES = (TOP_SHARE, GINI)
METRICS = (TOP_SHARE, GINI, SURVIVORS, INFLUENCERS)

# Column names in the per-run table.
FINAL_STEP = "final-step"
TOP_SHARE_AT_START = "top-restaurant-share-at-start"
INFLUENCERS_AT_STEP_1 = "active-influencers-at-step-1"
MAX_INFLUENCERS = "max-active-influencers"
RUN_COLUMNS = [
    "run", CUSTOMERS, VARIANCE, FINAL_STEP,
    TOP_SHARE, GINI, SURVIVORS, INFLUENCERS,
    TOP_SHARE_AT_START, INFLUENCERS_AT_STEP_1, MAX_INFLUENCERS,
]


def find_header_line(path: Path) -> int:
    """Return the 0-based index of the table header in a BehaviorSpace CSV.

    BehaviorSpace puts a few lines of metadata (NetLogo version, model name,
    date, world size) above the actual table.
    """
    with open(path, "r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if line.startswith('"[run number]"'):
                return index
    raise ValueError(f'{path}: no line starts with "[run number]"')


def read_behaviorspace(path: Path, columns: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """Read a BehaviorSpace table export ("Table version 2.0")."""
    path = Path(path)
    header = find_header_line(path)
    wanted = None if columns is None else set(columns)
    return pd.read_csv(
        path,
        skiprows=header,
        usecols=None if wanted is None else (lambda c: c in wanted),
    )


def per_run_table(raw: pd.DataFrame) -> pd.DataFrame:
    """Collapse a run-per-tick BehaviorSpace table to one row per run.

    The outcome columns hold the values at the last recorded tick. When the
    model's ``go`` procedure calls ``stop`` (here: when one restaurant or none
    is left open), BehaviorSpace does not record that tick, so the last
    recorded tick is the one just before the final closures, or the time limit.
    """
    needed = [RUN, STEP, CUSTOMERS, VARIANCE, *METRICS]
    missing = [c for c in needed if c not in raw.columns]
    if missing:
        raise KeyError(f"missing columns: {missing}")

    data = raw[needed].sort_values([RUN, STEP], kind="mergesort")
    by_run = data.groupby(RUN, sort=True)

    last = by_run.tail(1).set_index(RUN)
    first = by_run.head(1).set_index(RUN)
    step1 = data[data[STEP] == 1].set_index(RUN)

    runs = pd.DataFrame(index=last.index)
    runs[CUSTOMERS] = last[CUSTOMERS]
    runs[VARIANCE] = last[VARIANCE]
    runs[FINAL_STEP] = last[STEP].astype(int)
    for metric in METRICS:
        runs[metric] = last[metric]
    runs[TOP_SHARE_AT_START] = first[TOP_SHARE]
    runs[INFLUENCERS_AT_STEP_1] = step1[INFLUENCERS].reindex(runs.index)
    runs[MAX_INFLUENCERS] = by_run[INFLUENCERS].max()

    runs = runs.reset_index().rename(columns={RUN: "run"})
    runs["run"] = runs["run"].astype(int)
    return runs[RUN_COLUMNS]


def ci95(values: pd.Series) -> float:
    """Half-width of a normal-approximation 95 % confidence interval of the mean."""
    n = values.count()
    if n <= 1:
        return float("nan")
    return 1.96 * values.std(ddof=1) / math.sqrt(n)


def summarise(runs: pd.DataFrame, outcomes: Iterable[str] = OUTCOMES) -> pd.DataFrame:
    """Mean, standard deviation, count and CI95 of each outcome per setting pair."""
    aggregations = {}
    for outcome in outcomes:
        aggregations[f"{outcome}_mean"] = (outcome, "mean")
        aggregations[f"{outcome}_std"] = (outcome, "std")
        aggregations[f"{outcome}_n"] = (outcome, "count")
        aggregations[f"{outcome}_ci95"] = (outcome, ci95)
    return (
        runs.groupby([CUSTOMERS, VARIANCE], as_index=False)
        .agg(**aggregations)
        .sort_values([CUSTOMERS, VARIANCE], kind="mergesort")
        .reset_index(drop=True)
    )


def settings_change(runs: pd.DataFrame) -> Optional[Tuple[float, float]]:
    """Find where the fixed (not swept) settings changed during the sweep.

    With softmax-variance 0 every restaurant starts with the same money, so a
    run either hires one influencer per restaurant on the first tick or hires
    none; which one happens depends only on the fixed settings. If the share of
    such runs that hire on tick 1 is 0 for every customer count up to some value
    and 1 from the next value on (or the other way round), the fixed settings
    must have differed between those two groups of runs. Returns the two
    neighbouring customer counts, or None when every customer count behaves the
    same way.
    """
    equal_start = runs[runs[VARIANCE] == 0]
    hired = (
        equal_start.assign(hired=equal_start[INFLUENCERS_AT_STEP_1] > 0)
        .groupby(CUSTOMERS)["hired"]
        .mean()
        .sort_index()
    )
    if hired.empty or not set(hired.unique()) <= {0.0, 1.0}:
        return None
    values = hired.to_numpy()
    flips = np.flatnonzero(np.diff(values) != 0)
    if len(flips) != 1:
        return None
    i = int(flips[0])
    return float(hired.index[i]), float(hired.index[i + 1])


def choose_example_runs(
    runs: pd.DataFrame,
    num_customers: float,
    variances: Iterable[float] = (0, 10, 20),
    outcome: str = TOP_SHARE,
) -> List[int]:
    """Pick one typical run per softmax-variance value at a fixed customer count.

    For each value, the run whose final ``outcome`` is closest to the median of
    its grid cell is chosen (the lowest run number wins ties).
    """
    chosen: List[int] = []
    for variance in variances:
        cell = runs[(runs[CUSTOMERS] == num_customers) & (runs[VARIANCE] == variance)]
        if cell.empty:
            raise ValueError(f"no runs with {CUSTOMERS} = {num_customers:g} and {VARIANCE} = {variance:g}")
        distance = (cell[outcome] - cell[outcome].median()).abs()
        ranked = cell.assign(distance=distance).sort_values(["distance", "run"], kind="mergesort")
        chosen.append(int(ranked["run"].iloc[0]))
    return chosen
