# Restaurant ecosystem

An agent-based model of six restaurants competing for customers, written in
NetLogo. Restaurants that have spare cash can hire influencers, who walk around
and send customers to them. I built it in October 2025 as a solo assignment for
the Collective Intelligence course of the AI MSc at ELTE, Budapest, and
reworked the analysis in November 2026.

![The model running in NetLogo](figures/simulation.gif)

## How the model works

- Six restaurants (Thai, Mexican, Italian, Japanese, Indian, Greek) sit on a
  circle around the centre of the map. Each covers a small disc of patches
  and has a cash balance. Price level and quality (0.7 to 1) are drawn
  separately for every patch, and a customer judges a restaurant by one of
  its patches picked at random.
- `softmax-variance` sets how unequal the starting cash is. `total-budget` is
  split by a softmax over six random numbers drawn from 0 to
  `softmax-variance`. At 0 every restaurant gets the same amount.
- Customers start in the centre and wander. Once hungry, they score every open
  restaurant on quality, price, distance and cuisine, weighted by their own
  preferences and by the weight sliders, and walk to the best one. Each visit
  pays the restaurant 50 to 69.
- Every 24 ticks each restaurant pays `maintenance-cost`. A restaurant holding
  more than twice `influencer-price` hires a free influencer for
  `influencer-duration` ticks. While hired, the influencer sends customers it
  meets who are getting hungry to that restaurant.
- A restaurant whose cash reaches zero closes for good. A run stops when at
  most one restaurant is still open.

The model reports `top-restaurant-share` (the richest open restaurant's share
of the cash held by all open restaurants), `gini-income` (the Gini coefficient
of that cash; despite the name it measures cash held, not income),
`surviving-restaurants` and `active-influencers`.

## Running it

Open `model/restaurant-ecosystem.nlogox` in [NetLogo 7.0.0](https://www.netlogo.org/),
press `setup`, then `go`.

The analysis needs Python 3.10 or later:

```bash
pip install -r requirements.txt
python -m analysis.analyse sweep-2025
python -m pytest
```

`analysis.analyse sweep-2025` reads `data/sweep-2025/runs.csv` and rebuilds `data/sweep-2025/summary.csv`,
`data/sweep-2025/tipping_points.csv` and the figures. To start from a raw BehaviorSpace
export instead, run `python -m analysis.extract path/to/experiment.csv sweep-2025`
first; the raw file from 2025 (367 MB) is not in this repository.

## The 2025 parameter sweep

The BehaviorSpace experiment `experiment1` in the model file varied two
settings:

- `num-customers`: 1, 10, 20, ..., 250 (26 values);
- `softmax-variance`: 0, 2, 4, ..., 20 (11 values).

That is 286 combinations with 20 runs each, 5,720 runs in all, each stopped
after at most 10,000 ticks. The coursework report described a finer grid
(steps of 1 and 5); the data show the grid above. `data/sweep-2025/runs.csv` has one row
per run and `data/sweep-2025/summary.csv` the mean, standard deviation and 95 %
confidence interval of each outcome per combination.

Outcomes are read at the last recorded tick of each run. NetLogo does not
record the tick on which a run stops, so this is the state just before the
final closures, or tick 10,000.

### The fixed settings changed halfway through

The experiment sets only the two swept values; every other slider is taken
from the interface while it runs. The data show that these other settings
were not the same for the whole sweep. Runs 1 to 2640 (1 to 110 customers)
and runs 2641 to 5720 (120 to 250 customers) come from two different set-ups:

- With `softmax-variance` 0 every restaurant starts with the same cash, so the
  first tick depends only on the fixed settings. In all 280 such runs with 120
  or more customers, six influencers are hired on the first tick and the run
  stops at tick 72 with all six restaurants still open, because they all go
  bankrupt on the same tick. In none of the 240 such runs with 110 or fewer
  customers is an influencer hired on the first tick.
- Runs with 120 or more customers stop by tick 288 at the latest (median 72).
  Runs with 110 or fewer have a median of 576 ticks, and 325 of them reach
  the 10,000-tick limit.

Running the saved model file headless on the 128 x 128 map used in 2025
reproduces the second group, also with 1 and 110 customers. The settings of
the first group were not recorded.

In the second group, customers start in the centre, move about 0.25 patches
per tick and the nearest restaurant patch is about 38 patches away, so no
customer can reach a restaurant before about tick 150. 3,064 of the 3,080
runs with 120 or more customers stop before tick 150. Their outcome is
settled by the starting cash and by spending on influencers before customers
play any part.

### Tipping points

The 2025 analysis marked the cell with the steepest slope of the mean surface
as the tipping point. On this data that is the corner cell (1 customer,
`softmax-variance` 0) for both outcomes, which only says that this cell
differs from both of its neighbours (see `tests/test_old_method.py`).

`analysis/tipping.py` replaces it. Along each line of the grid (one customer
count with all variances, or one variance with all customer counts) it takes
the largest change between neighbouring settings and counts it as a tipping
point when:

1. the change is more than half of the change along the whole line, and
2. Welch's t-test on the two cells gives p < 0.05 after a Bonferroni
   correction for every neighbouring pair tested in that direction.

Results (`data/sweep-2025/tipping_points.csv`):

| Outcome | Along | Lines with a tipping point | Where |
|---|---|---|---|
| top-restaurant-share | softmax-variance | 10 of 26 | all between 0 and 2 |
| gini-income | softmax-variance | 12 of 26 | all between 0 and 2 |
| top-restaurant-share | num-customers | 1 of 11 | between 110 and 120, at variance 0 |
| gini-income | num-customers | 0 of 11 | |

There is no tipping point near `softmax-variance` 5 to 7, the region the
coursework report pointed to. The step from 0 to 2 is the step from identical
to unequal starting cash: with identical restaurants, the runs with 120 or
more customers end with all six open and an even split. The grid cannot say
where between 0 and 2 the change happens, and several of these steps only
just pass the "more than half" test (column `share_of_range`). The single step
along `num-customers` sits exactly where the fixed settings changed.

So this sweep does not support a claim that the model has a tipping point.

## Figures

![Mean top-restaurant share per combination](figures/sweep-2025/heatmap_top-restaurant-share.png)

![Mean Gini coefficient per combination](figures/sweep-2025/heatmap_gini-income.png)

The dashed line marks where the fixed settings changed; orange marks show the
steps the detector flagged.

![Example runs with 100 customers](figures/sweep-2025/time_series_examples.png)

Three runs with 100 customers, one each at `softmax-variance` 0, 10 and 20,
each the run closest to the median outcome of its combination
(`data/sweep-2025/time_series_examples.csv`). They come from the first group of runs.

## Repository layout

| Path | Contents |
|---|---|
| `model/restaurant-ecosystem.nlogox` | the NetLogo model, with the 2025 BehaviorSpace experiment |
| `analysis/` | extraction, summary, tipping-point detection and figures |
| `data/sweep-2025/runs.csv` | one row per run of the 2025 sweep |
| `data/sweep-2025/summary.csv` | per-combination statistics |
| `data/sweep-2025/tipping_points.csv` | largest step on every grid line and the test results |
| `data/sweep-2025/time_series_examples.csv` | every tick of the three example runs |
| `tests/` | unit tests, and checks of every number quoted above |

## Licence

MIT, see [LICENSE](LICENSE).
