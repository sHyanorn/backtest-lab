# backtest-lab

[![CI](https://github.com/sHyanorn/backtest-lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/sHyanorn/backtest-lab/actions/workflows/ci.yml?query=branch%3Amain) **Dashboard: [shyanorn.github.io/backtest-lab](https://shyanorn.github.io/backtest-lab/)**

backtest-lab tests whether the best setting of a parameter search is probably overfit and, as a separate question, whether any setting beats buy and hold. It reads the daily returns that any backtester gives, in one command, or runs the search itself on daily prices and a strategy you write in Python.

- **A search without skill still finds a winner.** The best of 100 random strategies on SPY has a Sharpe ratio of 0.23, and it fails 6 of the 8 overfitting checks.
- **Two common strategies come out borderline.** The best moving-average and momentum settings on SPY, with Sharpe ratios of 0.80 and 0.79, each pass 7 checks and fall short of a pass on 1.
- **Neither is shown to beat buy and hold.** On the US market from 1926 to 1993 and on eight ETFs, the smallest p-values, corrected for the settings and tests tried, are 1.0 and 0.928, where a finding needs 0.05 or less.

These searches and tests were registered before any strategy was run on their data.

## Test your strategy

### From the returns of any backtester

Write a CSV file with the date first and then, for every setting you tried, a column of its daily returns after costs. One command tests the winner. The file here holds 19 moving averages on synthetic prices, and holding those prices as the benchmark. This needs Python 3.12 or later and backtest-lab 0.3.0 or later:

```bash
pip install backtest-lab
curl -O https://raw.githubusercontent.com/sHyanorn/backtest-lab/main/tests/data/returns.csv
backtest-lab report returns.csv --benchmark XYZ
```

```text
returns.csv: 19 settings on 1,800 shared days, 2018-10-09 to 2025-09-01

Verdict: fail. 3 of 8 checks fail (Holdout split, Walk-forward analysis, Probability of
  backtest overfitting): the selected setting's performance may well be an artefact of
  the parameter search.
...
Best setting: days=170
                   best setting           XYZ
Sharpe ratio               0.47          0.62
Yearly return              5.1%          8.6%
Yearly volatility         12.0%         15.3%
p-values of all settings against XYZ: 1.000 in Sharpe ratio, 1.000 in mean return; 0.05
  or less is evidence that some setting beats it
```

The dots stand for a sentence on each check. [The guide](https://github.com/sHyanorn/backtest-lab/blob/main/docs/GUIDE.md#returns-from-any-backtester) has the lines that write the file from vectorbt, backtrader and backtesting.py, and the options for percent, equity curves and markets open every day. `--json FILE` writes the whole report.

### With a strategy written in Python

The package's own engine fills orders at the next open, checks a strategy for look-ahead and keeps a ledger of your searches. This imports the synthetic prices; [the guide](https://github.com/sHyanorn/backtest-lab/blob/main/docs/GUIDE.md#prices-from-a-csv-file) says how to import yours:

```bash
curl -O https://raw.githubusercontent.com/sHyanorn/backtest-lab/main/tests/data/XYZ.csv
python -m backtest_lab.data.update --csv XYZ.csv   # stores XYZ in data/
```

A strategy is a frozen dataclass whose fields are its parameters. `weights` gives the target decided at each close, which trades at the next open, and `warmup` the rows it needs before the first one. Save this as `above_average.py`:

```python
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from backtest_lab.data.store import connect, load_prices
from backtest_lab.strategies import MarketData


@dataclass(frozen=True)
class AboveAverage:
    """Long while the close is above its moving average."""

    ticker: str = "XYZ"
    days: int = 100

    @property
    def warmup(self) -> int:
        return self.days - 1

    def weights(self, data: MarketData) -> pd.DataFrame:
        close = data.prices.close[[self.ticker]]
        average = close.rolling(self.days).mean()
        return (close > average).astype(float).where(average.notna())


data = MarketData(load_prices(connect(Path("data/raw")), ["XYZ"]))
```

This searches its parameter and tests the winner, at 1 bp fees and 5 bps slippage a side. Save it beside the other as `search.py` and run `python search.py`:

```python
from pathlib import Path

from above_average import AboveAverage, data
from backtest_lab.validation.ledger import Ledger
from backtest_lab.validation.report import build_report, buy_and_hold
from backtest_lab.validation.search import Grid, run_grid
from backtest_lab.validation.snooping import compare

if __name__ == "__main__":  # the search's worker processes import this file
    grid = Grid.of({"days": range(20, 201, 10)})
    trials = run_grid(AboveAverage, grid, data, ledger=Ledger(Path("ledger")))
    report = build_report(trials, data, "XYZ")
    print(report.selected.params, report.overall.summary)

    held = buy_and_hold("XYZ", data, trials.costs)[trials.returns.index].to_numpy()
    tests = compare(trials.returns.to_numpy(), held, mean_block=10, reps=10_000, seed=0)
    for criterion, test in tests.items():
        print(f"{criterion}: p-value {test.spa.consistent:.3f}")
```

```text
{'days': 170} 3 of 8 checks fail (Holdout split, Walk-forward analysis, Probability of backtest overfitting): the selected setting's performance may well be an artefact of the parameter search.
sharpe_difference: p-value 1.000
mean_difference: p-value 1.000
```

- **The verdict** is the worst of eight checks: pass, borderline or fail. A pass, on every check, says that the winner's Sharpe ratio is above zero and unlikely to be a product of the search alone. When PBO alone falls short, the verdict says how often the best setting of one half of the history ranked in the lower half of the settings on the other; the settings may be equally good or equally lucky, and the p-values tell more.
- **The p-values** test the whole grid against buy and hold, in Sharpe ratio and in mean return. At 0.05 or less, there is evidence that some setting beats it, with the size of this grid allowed for, but not your other grids or the use of two criteria. The 1.000 here says that no setting is even ahead of it.
- **The ledger** keeps every grid you run in Python, and a report counts all of them on the same dates. Keep one ledger per study. The command counts the columns of its file.

| Check | What it asks |
|---|---|
| Holdout split | Does the best setting of the first 70% of the history keep its Sharpe ratio over the rest? |
| Walk-forward analysis | With the setting picked again every year, how does the next year go? |
| Purged cross-validation | Does the pick hold on held-out folds, with overlapping days removed? |
| Probability of backtest overfitting (PBO) | How often does the winner on one half of the history rank in the bottom half on the other? |
| Deflated Sharpe ratio (DSR) | How probable is a true Sharpe ratio above a bar that rises with the number of settings and the spread of their Sharpe ratios? |
| Probabilistic Sharpe ratio | How probable is a true Sharpe ratio above zero, with the search ignored? |
| Minimum backtest length | Is the history long enough for that many settings? |
| Parameter sensitivity | Do neighbouring settings keep the Sharpe ratio? |

[docs/GUIDE.md](https://github.com/sHyanorn/backtest-lab/blob/main/docs/GUIDE.md) has [the dashboard on your own prices](https://github.com/sHyanorn/backtest-lab/blob/main/docs/GUIDE.md#in-the-browser), stop-losses and other orders, the table of trades, cash and borrow rates, notebooks and each check's own numbers.

## Results

Three searches on SPY from 1993 to October 2026:

| Search | Settings | Best setting | Sharpe ratio | Buy and hold's | Verdict |
|---|---|---|---|---|---|
| Moving-average crossover | 128 | fast 10, slow 200, long only | 0.80 | 0.64 | Borderline: DSR 0.945, below 0.95 |
| Time-series momentum | 34 | lookback 273, long only | 0.79 | 0.65 | Borderline: PBO 0.12, above 0.10 |
| Random-signal control | 100 | seed 55 | 0.23 | 0.64 | Fail on 6 of 8 checks |

- Returns are net of 1 bp fees and 5 bps slippage per side, with no borrow fee on shorts, and Sharpe ratios are annualized.
- The moving average has a higher Sharpe ratio than buy and hold because its volatility is lower (12.5% against 18.7%), and its CAGR is lower too (9.7% against 10.8%).
- Both searches mainly found that long only beats long/short on SPY. Among the long-only settings, picking the best is [not shown to beat picking at random](https://github.com/sHyanorn/backtest-lab/blob/main/docs/DEMO.md#long-only-against-longshort): their PBO, computed after the results were known, is 0.42 and 0.72.
- One of the control's six failures, parameter sensitivity, is uninformative, since neighbouring seeds are unrelated.

![The dashboard for the moving-average search: a borderline verdict with one borderline check out of eight, a separate table against SPY buy and hold, and equity on a log scale with drawdown below it from 1994 to 2026.](https://raw.githubusercontent.com/sHyanorn/backtest-lab/main/docs/images/dashboard.png)

### Against buy and hold

On the US market from 1926 to 1993, no setting of either grid is shown to beat buy and hold in Sharpe ratio or in mean return after correcting for the grids and for the 4 families (smallest Holm-adjusted p 1.0). On the eight ETFs, no setting of either grid is shown to beat buy and hold in Sharpe ratio or in mean return after correcting for the grids and for the 32 families (smallest Holm-adjusted p 0.928).

The grids are those of the moving-average and momentum searches, on samples they never saw. A family is one sample, one grid and one criterion, and Holm's method corrects for testing several. Small true differences are unlikely to be found: as a rough guide for a long-only setting, a finding needs an annualized Sharpe ratio higher by about 0.25 to 0.28 on the US market and 0.45 to 0.55 on an ETF.

[docs/DEMO.md](https://github.com/sHyanorn/backtest-lab/blob/main/docs/DEMO.md) has every check and family, the samples and costs, and the analyses made after the results were known, labelled post hoc.

## Check the work

- **Methods:** [docs/METHODS.md](https://github.com/sHyanorn/backtest-lab/blob/main/docs/METHODS.md) gives each check's formula, source and tests.
- **Registration:** [the searches](https://github.com/sHyanorn/backtest-lab/blob/main/docs/DECISIONS.md#d021-pre-registered-demo), [the verdict thresholds](https://github.com/sHyanorn/backtest-lab/blob/main/docs/DECISIONS.md#d022-credibility-report-verdicts) and [the tests against buy and hold](https://github.com/sHyanorn/backtest-lab/blob/main/docs/DECISIONS.md#d043-registered-tests-against-buy-and-hold-on-samples-the-grids-never-saw) were fixed in advance.
- **Results:** the files in `results/` are fixed, and CI checks their SHA-256. [The notebook](https://github.com/sHyanorn/backtest-lab/blob/main/notebooks/demo.ipynb) derives each report's statistics again from the inputs stored in it, and [DEMO.md](https://github.com/sHyanorn/backtest-lab/blob/main/docs/DEMO.md#reproduce) has the commands that rerun the studies.
- **Code:** from a clone, these run the tests and checks:

```bash
uv sync --group notebook && uv run python notebooks/run.py --check
uv run pytest && uv run ruff check . && uv run mypy
cd web && npm ci && npm test && npm run build && npx playwright install chromium && npm run e2e
```

## Limits

- **A pass is no proof of timing ability.** In a market that rose over the sample, a long-only setting with no timing ability often comes out borderline or passing. No check compares it with buy and hold; only the p-values do.
- **A report needs six years of days, and a pass ten independent settings.** The six years are 1,512 trading days that all settings share. PBO and DSR cannot pass with fewer than 10 effectively independent settings, and the 19 averages above count as about 3.
- **A pass takes a strong strategy.** In simulated searches of 50 settings over 10 years, a best setting with a true Sharpe ratio of 1 after costs passed in 3% to 6% of cases, one of 2 in 36% to 84% and one of 3 in 84% to 98%, by the kind of grid; of 1,200 searches without skill, none passed. [The guide](https://github.com/sHyanorn/backtest-lab/blob/main/docs/GUIDE.md#what-a-pass-takes) has other lengths.
- **The look-ahead check is partial.** A search stops when its first or last setting reads later prices at one of up to 20 closes. A look-ahead that shows only elsewhere [passes](https://github.com/sHyanorn/backtest-lab/blob/main/docs/GUIDE.md#the-look-ahead-check). So does a signal computed outside `weights`, such as a file of predictions: make the forecast for a date from data up to that date's close, model fitting included.
- **Cash earns nothing and shorts pay 25 bps a year** unless you [set other rates](https://github.com/sHyanorn/backtest-lab/blob/main/docs/GUIDE.md#costs-borrow-fee-and-cash).
- **The fetched data know the future in two ways.** The individual stocks were chosen because they exist today, which is [survivorship bias](https://github.com/sHyanorn/backtest-lab/blob/main/docs/DECISIONS.md#d009-instrument-universe), and macro data is the [latest revised vintage](https://github.com/sHyanorn/backtest-lab/blob/main/docs/DECISIONS.md#d010-macro-publication-lag-and-revisions).

For research and education only. Not investment advice. MIT licence.
