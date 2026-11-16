"""Reduce a raw BehaviorSpace export to the small files kept in data/<sweep>/.

The raw export has one row per run per tick (367 MB for the 2025 sweep) and is
not kept in the repository. This script writes, in data/<sweep>/:

* raw_header.csv: the metadata lines above the table (NetLogo version,
  experiment, start time, world size);
* runs.csv: one row per run;
* time_series_examples.csv: every recorded tick of the runs drawn in
  figures/<sweep>/time_series_examples.png.

Usage:
    python -m analysis.extract path/to/experiment.csv sweep-2026
"""

from __future__ import annotations

import argparse
from pathlib import Path

from analysis import sweep

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_CUSTOMERS = 100


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("raw_csv", type=Path, help="BehaviorSpace table export")
    parser.add_argument("sweep", help="folder name under data/, e.g. sweep-2026")
    parser.add_argument("--example-customers", type=float, default=EXAMPLE_CUSTOMERS,
                        help="customer count of the example runs (default: %(default)s)")
    args = parser.parse_args()
    out = ROOT / "data" / args.sweep

    columns = [sweep.RUN, sweep.STEP, sweep.CUSTOMERS, sweep.VARIANCE, *sweep.METRICS]
    raw = sweep.read_behaviorspace(args.raw_csv, columns)
    print(f"read {len(raw):,} rows")

    runs = sweep.per_run_table(raw)
    out.mkdir(parents=True, exist_ok=True)

    # Keep BehaviorSpace's metadata lines (NetLogo version, date, world size).
    with open(args.raw_csv, "r", encoding="utf-8") as handle:
        header = [next(handle) for _ in range(sweep.find_header_line(args.raw_csv))]
    (out / "raw_header.csv").write_text("".join(header), encoding="utf-8")
    runs.to_csv(out / "runs.csv", index=False)
    print(f"wrote {len(runs):,} runs to {out / 'runs.csv'}")

    examples = sweep.choose_example_runs(runs, args.example_customers)
    series = (
        raw[raw[sweep.RUN].isin(examples)]
        [[sweep.RUN, sweep.CUSTOMERS, sweep.VARIANCE, sweep.STEP, sweep.TOP_SHARE, sweep.SURVIVORS]]
        .rename(columns={sweep.RUN: "run", sweep.STEP: "step"})
        .sort_values(["run", "step"], kind="mergesort")
    )
    series.to_csv(out / "time_series_examples.csv", index=False)
    print(f"wrote {len(series):,} rows for runs {examples} to {out / 'time_series_examples.csv'}")


if __name__ == "__main__":
    main()
