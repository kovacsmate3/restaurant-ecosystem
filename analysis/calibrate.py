"""Find slider values that reproduce the first half of the 2025 sweep.

The 2025 runs with 1 to 110 customers used slider values that were never
recorded (see README). The calibration experiment in model/calibration-2026.xml
tries 3 maintenance costs x 4 influencer prices in six grid cells, 20 runs
each. For every candidate and cell, two-sample Kolmogorov-Smirnov tests compare
the final tick and the final top-restaurant-share with the 20 recorded 2025
runs of the same cell.

Usage:
    python -m analysis.calibrate path/to/calibration.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from scipy import stats

from analysis import sweep

ROOT = Path(__file__).resolve().parent.parent
CANDIDATE_COLUMNS = ["maintenance-cost", "influencer-price"]
COMPARED = [sweep.FINAL_STEP, sweep.TOP_SHARE]


def calibration_runs(raw: pd.DataFrame, candidate_columns: List[str] = CANDIDATE_COLUMNS) -> pd.DataFrame:
    """Per-run table that also keeps the candidate slider values."""
    candidates = raw.groupby(sweep.RUN)[candidate_columns].first()
    runs = sweep.per_run_table(raw).set_index("run")
    return runs.join(candidates).reset_index()[["run", *candidate_columns, *runs.columns]]


def score(runs: pd.DataFrame, reference: pd.DataFrame,
          candidate_columns: List[str] = CANDIDATE_COLUMNS, alpha: float = 0.05) -> pd.DataFrame:
    """One row per candidate: mean KS distance per compared column and rejected tests."""
    cells = runs[[sweep.CUSTOMERS, sweep.VARIANCE]].drop_duplicates().sort_values([sweep.CUSTOMERS, sweep.VARIANCE])
    rows = []
    for values, group in runs.groupby(candidate_columns, sort=True):
        row = dict(zip(candidate_columns, values))
        distances = {column: [] for column in COMPARED}
        rejected = 0
        for customers, variance in cells.itertuples(index=False):
            ours = group[(group[sweep.CUSTOMERS] == customers) & (group[sweep.VARIANCE] == variance)]
            theirs = reference[(reference[sweep.CUSTOMERS] == customers) & (reference[sweep.VARIANCE] == variance)]
            if ours.empty or theirs.empty:
                raise ValueError(f"no runs for {customers:g} customers, variance {variance:g}")
            for column in COMPARED:
                result = stats.ks_2samp(ours[column], theirs[column])
                distances[column].append(result.statistic)
                rejected += result.pvalue < alpha
        for column in COMPARED:
            row[f"mean_ks_{column}"] = float(np.mean(distances[column]))
        row["tests_rejected"] = int(rejected)
        row["tests"] = len(cells) * len(COMPARED)
        rows.append(row)
    return (pd.DataFrame(rows)
            .sort_values(["tests_rejected", f"mean_ks_{sweep.FINAL_STEP}"], kind="mergesort")
            .reset_index(drop=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("raw_csv", type=Path, help="BehaviorSpace export of the calibration experiment")
    args = parser.parse_args()
    out = ROOT / "data" / "calibration-2026"
    out.mkdir(parents=True, exist_ok=True)

    raw = sweep.read_behaviorspace(args.raw_csv)
    runs = calibration_runs(raw)
    runs.to_csv(out / "runs.csv", index=False)
    reference = pd.read_csv(ROOT / "data" / "sweep-2025" / "runs.csv")
    scores = score(runs, reference)
    scores.to_csv(out / "scores.csv", index=False)
    print(scores.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
