"""Rebuild a sweep's summary, tipping-point table and figures from its runs.csv.

Reads data/<sweep>/runs.csv and writes data/<sweep>/summary.csv,
data/<sweep>/tipping_points.csv and the figures in figures/<sweep>/.

Usage:
    python -m analysis.analyse sweep-2026
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from analysis import figures, sweep, tipping

ROOT = Path(__file__).resolve().parent.parent
DIRECTIONS = [
    (sweep.VARIANCE, sweep.CUSTOMERS),   # along softmax-variance, one line per customer count
    (sweep.CUSTOMERS, sweep.VARIANCE),   # along num-customers, one line per variance
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sweep", help="folder name under data/, e.g. sweep-2025 or sweep-2026")
    args = parser.parse_args()
    args.data = ROOT / "data" / args.sweep
    args.figures = ROOT / "figures" / args.sweep

    runs = pd.read_csv(args.data / "runs.csv")
    summary = sweep.summarise(runs)
    summary.to_csv(args.data / "summary.csv", index=False)

    change = sweep.settings_change(runs)
    print(f"{len(runs):,} runs in {len(summary)} setting pairs")
    if change:
        print(f"fixed settings differ between {change[0]:g} and {change[1]:g} customers")

    tables = []
    for outcome in sweep.OUTCOMES:
        for along, across in DIRECTIONS:
            table = tipping.find_tipping_points(summary, outcome, along, across)
            tables.append(table)
            info = tipping.describe(table)
            print(f"{outcome}, along {along}: tipping point on {info['lines_with_tipping_point']} "
                  f"of {info['lines']} lines {info['tipping_point_places']}; "
                  f"largest steps {info['largest_step_places']}")
    found = pd.concat(tables, ignore_index=True)
    found.to_csv(args.data / "tipping_points.csv", index=False)

    args.figures.mkdir(parents=True, exist_ok=True)
    for outcome in sweep.OUTCOMES:
        figures.heatmap(
            summary, outcome, args.figures / f"heatmap_{outcome}.png",
            settings_change=change,
            tipping=found[found["outcome"] == outcome],
            tipping_source=f"data/{args.sweep}/tipping_points.csv",
        )
    examples = args.data / "time_series_examples.csv"
    if examples.exists():
        figures.time_series(pd.read_csv(examples), args.figures / "time_series_examples.png")
    print(f"wrote {args.data / 'summary.csv'}, {args.data / 'tipping_points.csv'} and figures in {args.figures}")


if __name__ == "__main__":
    main()
