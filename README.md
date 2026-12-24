# backtest-lab

[![CI](https://github.com/sHyanorn/backtest-lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/sHyanorn/backtest-lab/actions/workflows/ci.yml?query=branch%3Amain) **Dashboard: [shyanorn.github.io/backtest-lab](https://shyanorn.github.io/backtest-lab/)**

You tried many settings of a trading strategy, and the best one looks good. backtest-lab tests whether that one is probably overfit and, as a separate question, whether any setting beats buy and hold. One command reads the daily returns that any backtester gives. Or it runs the search itself, on daily prices and a strategy you write in Python.

- **A search without skill still finds a winner.** The best of 100 random strategies on SPY has a Sharpe ratio of 0.23. It fails 6 of the 8 overfitting checks.
- **Two common strategies come out borderline.** The best moving-average and momentum settings on SPY have Sharpe ratios of 0.80 and 0.79. Each passes 7 checks and falls short on 1.
- **Neither is shown to beat buy and hold,** on the US market from 1926 to 1993 or on eight ETFs.

## Test your strategy

### From the returns of any backtester

Write a CSV file with the date first and then, for every setting you tried, a column of its daily returns after costs. The file here holds 19 moving averages on synthetic prices, and holding those prices as the benchmark. With Python 3.12 or later:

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

The best average, 170 days, is not to be trusted: the search may well have made it, and holding the prices did better. The dots stand for a sentence on each check.

[The guide](https://github.com/sHyanorn/backtest-lab/blob/main/docs/GUIDE.md#returns-from-any-backtester) has the lines that write the file from vectorbt, backtrader and backtesting.py, and the options for percent, equity curves and markets open every day. `--json FILE` writes the whole report.

### What the report tells you

- **The verdict** is the worst of eight checks: pass, borderline or fail. A pass says that the winner's Sharpe ratio is above zero and unlikely to be a product of the search alone.
- **The p-values** test all settings together against buy and hold. At 0.05 or less there is evidence that some setting beats it. They allow for the number of settings in the file. Your other searches are not counted. The 1.000 here says that no setting is even ahead.

The eight checks:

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

### With a strategy written in Python

The package's own engine fills orders at the next open, checks a strategy for look-ahead and keeps a ledger of your searches. This imports the synthetic prices; [the guide](https://github.com/sHyanorn/backtest-lab/blob/main/docs/GUIDE.md#prices-from-a-csv-file) says how to import yours:

```bash
curl -O https://raw.githubusercontent.com/sHyanorn/backtest-lab/main/tests/data/XYZ.csv
python -m backtest_lab.data.update --csv XYZ.csv   # stores XYZ in data/
```

A strategy is a frozen dataclass whose fields are its parameters. `weights` gives the target decided at each close, and `warmup` the rows it needs before the first one. Save this as `above_average.py`:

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

**The ledger** keeps every grid you run, and a report counts all of them on the same dates. Keep one ledger per study.

[docs/GUIDE.md](https://github.com/sHyanorn/backtest-lab/blob/main/docs/GUIDE.md) has [the dashboard on your own prices](https://github.com/sHyanorn/backtest-lab/blob/main/docs/GUIDE.md#in-the-browser), stop-losses and other orders, the table of trades, notebooks and each check's own numbers.

## Results

The two common strategies come close to a pass on SPY, and the random one fails. The searches run from 1993 to October 2026:

| Search | Settings | Best setting | Sharpe ratio | Buy and hold's | Verdict |
|---|---|---|---|---|---|
| Moving-average crossover | 128 | fast 10, slow 200, long only | 0.80 | 0.64 | Borderline: DSR 0.945, below 0.95 |
| Time-series momentum | 34 | lookback 273, long only | 0.79 | 0.65 | Borderline: PBO 0.12, above 0.10 |
| Random-signal control | 100 | seed 55 | 0.23 | 0.64 | Fail on 6 of 8 checks |

- Returns are net of 1 bp fees and 5 bps slippage per side, and Sharpe ratios are annualized.
- The moving average earns less than buy and hold, 9.7% a year against 10.8%. Its Sharpe ratio is higher because its volatility is lower, 12.5% against 18.7%.
- Both searches mainly found that long only beats long/short on SPY. Among the long-only settings, picking the best is [not shown to beat picking at random](https://github.com/sHyanorn/backtest-lab/blob/main/docs/DEMO.md#long-only-against-longshort).

![The dashboard for the moving-average search: a borderline verdict with one borderline check out of eight, a separate table against SPY buy and hold, and equity on a log scale with drawdown below it from 1994 to 2026.](https://raw.githubusercontent.com/sHyanorn/backtest-lab/main/docs/images/dashboard.png)

### Against buy and hold

On the US market from 1926 to 1993, no setting of either grid is shown to beat buy and hold in Sharpe ratio or in mean return after correcting for the grids and for the 4 families (smallest Holm-adjusted p 1.0). On the eight ETFs, no setting of either grid is shown to beat buy and hold in Sharpe ratio or in mean return after correcting for the grids and for the 32 families (smallest Holm-adjusted p 0.928).

The searches had not seen these samples, and [a family](https://github.com/sHyanorn/backtest-lab/blob/main/docs/DEMO.md#tests-against-buy-and-hold) is one sample, one grid and one of the two measures. A small edge would go unseen. A finding needs a Sharpe ratio higher by about 0.25 to 0.28 on the US market, and by 0.45 to 0.55 on an ETF.

## Check the work

The [searches](https://github.com/sHyanorn/backtest-lab/blob/main/docs/DECISIONS.md#d021-pre-registered-demo), the [thresholds](https://github.com/sHyanorn/backtest-lab/blob/main/docs/DECISIONS.md#d022-credibility-report-verdicts) and the [tests against buy and hold](https://github.com/sHyanorn/backtest-lab/blob/main/docs/DECISIONS.md#d043-registered-tests-against-buy-and-hold-on-samples-the-grids-never-saw) were fixed before any strategy was run on their data.

- [docs/METHODS.md](https://github.com/sHyanorn/backtest-lab/blob/main/docs/METHODS.md): each check's formula, source and tests
- [docs/DEMO.md](https://github.com/sHyanorn/backtest-lab/blob/main/docs/DEMO.md): every result, and [the commands that repeat them](https://github.com/sHyanorn/backtest-lab/blob/main/docs/DEMO.md#reproduce)
- [notebooks/demo.ipynb](https://github.com/sHyanorn/backtest-lab/blob/main/notebooks/demo.ipynb): each report's statistics, derived again from its inputs

## Limits

- **A pass is no proof of timing ability.** In a market that rose, a long-only setting without any often passes or comes out borderline. Only the p-values compare it with buy and hold.
- **A report needs six years of days, and a pass ten independent settings.** The six years are 1,512 trading days that all settings share. The 19 averages above are so alike that they count as about 3.
- **A pass takes a strong strategy.** Over 10 simulated years, a true Sharpe ratio of 1 passed in 3% to 6% of searches, one of 2 in 36% to 84%, and one of 3 in 84% to 98%. Of 1,200 searches without skill, none passed. [The guide](https://github.com/sHyanorn/backtest-lab/blob/main/docs/GUIDE.md#what-a-pass-takes) has other lengths.
- **Look-ahead can slip through.** The check recomputes the first and last settings of a search at up to 20 closes, and [cannot see into a file of predictions](https://github.com/sHyanorn/backtest-lab/blob/main/docs/GUIDE.md#the-look-ahead-check). Make the forecast for a date from data up to that date's close, model fitting included.
- **Cash earns nothing and shorts pay 25 bps a year** unless you [set other rates](https://github.com/sHyanorn/backtest-lab/blob/main/docs/GUIDE.md#costs-borrow-fee-and-cash).
- **The fetched stocks and macro data know the future.** The stocks were chosen [because they exist today](https://github.com/sHyanorn/backtest-lab/blob/main/docs/DECISIONS.md#d009-instrument-universe). Macro data is the [latest revision](https://github.com/sHyanorn/backtest-lab/blob/main/docs/DECISIONS.md#d010-macro-publication-lag-and-revisions).

For research and education only. Not investment advice. MIT licence.
