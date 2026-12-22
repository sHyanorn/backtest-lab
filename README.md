# backtest-lab

[![CI](https://github.com/sHyanorn/backtest-lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/sHyanorn/backtest-lab/actions/workflows/ci.yml?query=branch%3Amain) **Dashboard: [shyanorn.github.io/backtest-lab](https://shyanorn.github.io/backtest-lab/)**

A backtesting platform that tests whether a strategy is probably overfit. It runs a parameter search, then judges the winner with eight checks, among them walk-forward analysis, purged cross-validation, the probability of backtest overfitting (PBO) and the deflated Sharpe ratio (DSR). In three searches on SPY, registered before any strategy was run on real data, a random-signal control still found a winner with a positive Sharpe ratio, and it failed 6 of 8 checks. The moving-average and momentum searches came out borderline. The checks do not test timing ability, and none tests whether a result beats buy and hold. A separate study, registered before its runs, tests both grids against buy and hold on samples they never saw.

## Results

### Registered searches on SPY

Three searches on SPY from 1993 to October 2026, fixed before any strategy was run on real data ([D021](docs/DECISIONS.md#d021-pre-registered-demo)). The reports come from a single run. Returns are net of 1 bp fees and 5 bps slippage per side, with no borrow fee on shorts; Sharpe ratios are annualized.

| Search | Trials (independent, two estimates) | Selected setting | Sharpe, selected / buy and hold | Overfitting checks |
|---|---|---|---|---|
| Moving-average crossover | 128 (47.9, 72.6) | fast 10, slow 200, long only | 0.80 / 0.64 | Borderline: DSR 0.945, just below 0.95 |
| Time-series momentum | 34 (14.0, 20.2) | lookback 273, long only | 0.79 / 0.65 | Borderline: PBO 0.12, above 0.10 |
| Random-signal control | 100 (100.0, 99.7) | seed 55 | 0.23 / 0.64 | Fail on 6 of 8 checks, one of them sensitivity, which is uninformative for seeds |

![The dashboard for the moving-average search: a borderline verdict with one borderline check out of eight, a separate table against SPY buy and hold, and equity on a log scale with drawdown below it from 1994 to 2026.](docs/images/dashboard.png)

- Post hoc: for both real strategies, the main finding of the search is that long only beats long/short on SPY, which keeps their registered PBO well below 0.5. Within the long-only settings, picking the best is not shown to beat picking at random: PBO is 0.42 and 0.72, where searches with no skill averaged 0.488 with a standard deviation of 0.153 in the calibration of [D022](docs/DECISIONS.md#d022-credibility-report-verdicts), which used 100 trials.
- The moving average has a higher Sharpe ratio than buy and hold because its volatility is lower (12.5% against 18.7%). Its maximum drawdown is smaller (−21% against −55%) and its CAGR is lower (9.7% against 10.8%).
- Post hoc: the registered reports estimate the independent trials from the average correlation, the first figure in the table. The second, from the eigenvalues of the correlation matrix, was added afterwards ([D041](docs/DECISIONS.md#d041-two-estimates-of-the-independent-trials-and-a-floor-of-ten)); new reports use the larger of the two. With it the deflated Sharpe ratios are 0.919, 0.979 and 0.147, and every verdict stays as registered.

[DEMO.md](docs/DEMO.md) has every check, the selected settings against buy and hold, and the post hoc analysis, labelled as such. [The notebook](notebooks/demo.ipynb) re-derives each report's statistics from the inputs stored in it and applies the thresholds again.

### Tests against buy and hold

On the US market from 1926 to 1993, no setting of either grid is shown to beat buy and hold in Sharpe ratio or in mean return after correcting for the grids and for the 4 families (smallest Holm-adjusted p 1.0). On the eight ETFs, no setting of either grid is shown to beat buy and hold in Sharpe ratio or in mean return after correcting for the grids and for the 32 families (smallest Holm-adjusted p 0.928).

| Question | Families | Smallest Holm-adjusted p-value | Smallest p-value before Holm | Findings |
|---|---|---|---|---|
| US market, 1926 to 1993 | 4 | 1.0 | 0.6826 (moving average, Sharpe ratio) | 0 |
| Eight ETFs | 32 | 0.928 | 0.029 (SHY, momentum, Sharpe ratio) | 0 |

- Limit: D043 estimated, for orientation only, that a finding needs an annualized Sharpe difference of about 0.25 to 0.28 on the US market and 0.45 to 0.55 on an ETF for a long-only setting whose daily returns correlate about 0.8 with buy and hold and with independent returns, so smaller true differences are unlikely to be found.
- Limit: the ETFs cover SPY's years, and the grids hold conventional values, such as a 200-day average, whose popularity owes something to long US histories that include 1926 to 1993 (D043).
- Interpretation: the best settings' annualized Sharpe differences, 0.07 on the US market and at most 0.26 on an ETF (SHY, momentum), are below the sizes D043 estimated a finding needs.
- Post hoc: SPY over D021's sample was known before D043 and was rerun with D043's code. The smallest p-value of its 4 families is 0.3934 (momentum, Sharpe ratio). D021's two selected settings, tested alone, have p-values of 0.1065 (moving average) and 0.1158 (momentum) on the Sharpe ratio and 1.0 for both on the mean return.

[DEMO.md](docs/DEMO.md#tests-against-buy-and-hold) has every family, the variants reported beside the decision (other costs, block lengths and subperiods) and how to rerun the study.

## How it works

A parameter search runs every setting of a strategy's grid through a vectorized engine with costs. The selected setting is then judged by eight checks: a holdout split, walk-forward analysis, purged cross-validation, PBO, the deflated and probabilistic Sharpe ratios, the minimum backtest length and parameter sensitivity. [METHODS.md](docs/METHODS.md) gives each check's formula and source. Verdict thresholds were fixed in advance ([D022](docs/DECISIONS.md#d022-credibility-report-verdicts)). Pass, borderline and fail are the green, yellow and red verdicts of the reports, whose format is in [REPORT.md](docs/REPORT.md).

The tests against buy and hold were registered in [D043](docs/DECISIONS.md#d043-registered-tests-against-buy-and-hold-on-samples-the-grids-never-saw) before any strategy was run on these samples. They compare every setting of both grids with buy and hold of the same instrument on data the grids never saw: the value-weighted US stock market from 1926 to 1993, at 84 bps per side, and QQQ, IWM, EFA, EEM, TLT, IEF, SHY and GLD from their first bar to October 2026, at 6 bps per side. A family is one sample, one grid and one criterion. A finding needs a Holm-adjusted SPA consistent p-value of at most 0.05 ([METHODS.md](docs/METHODS.md#8-data-snooping-tests-against-a-benchmark-reality-check-spa-and-stepm)); [DEMO.md](docs/DEMO.md#tests-against-buy-and-hold) gives the samples, costs and tests in full.

## Install and run

Needs Python 3.12 or later. The latest release, 0.2.0, has no tag yet, so this installs main:

```bash
pip install "git+https://github.com/sHyanorn/backtest-lab"
```

The package, `src/backtest_lab/`, holds the data pipeline, the engine, the example strategies, the search with its checks and the API. The repository adds the dashboard in `web/`, the notebook, the registered and post hoc reports in `results/`, and the specification, methods, decisions and report format in `docs/`. The commands below run from a clone and need [uv](https://docs.astral.sh/uv/) and Node 22.12 or later. The API and the dev server each keep a terminal busy.

```bash
uv sync
uv run python -m backtest_lab.data.update            # prices and macro data into data/, not committed; twice a day at most, as BLS answers about 25 queries a day from one address and a run asks 8 (9 from 2027)
uv run uvicorn backtest_lab.api.main:app --host 127.0.0.1
cd web && npm ci && npm run dev                      # http://localhost:5173
```

With the API running, the dashboard adds a Custom sweep view that runs a parameter search and renders its report, which also counts the trials of earlier sweeps on the same data ([D048](docs/DECISIONS.md#d048-a-sweeps-report-counts-earlier-sweeps-on-the-same-data)). Without it, the dashboard shows the committed results, as the public site does. The registered results in `results/demo/` are not regenerated ([D032](docs/DECISIONS.md#d032-the-demo-results-stay-frozen-the-weekly-workflow-only-updates-data)); `uv run python -m backtest_lab.validation.demo --out /tmp/rerun` reruns the searches into another directory. The API has no authentication, so keep it on 127.0.0.1 ([D016](docs/DECISIONS.md#d016-api-scope-and-data)).

## Backtest one strategy

Prices of your own come from a CSV file named after its ticker; `tests/data/XYZ.csv` is a synthetic one to try:

```bash
uv run python -m backtest_lab.data.update --csv tests/data/XYZ.csv   # XYZ into data/
```

Files written by yfinance's `Ticker.history()` with its default settings import as they are. Any other needs the columns date, open, high, low, close and optionally volume, in any order and case, then one row per trading day, oldest first, with the date as YYYY-MM-DD and prices adjusted for splits and dividends, or an `Adj Close` column to adjust them by. The import runs the quality checks of fetched prices, prints each warning and error with its ticker and date, and stores nothing if a file has an error ([D050](docs/DECISIONS.md#d050-prices-from-a-csv-file)). The next `data.update` replaces a ticker it fetches, such as SPY, with Yahoo's prices. A restarted API offers the new tickers.

A strategy is a frozen dataclass whose fields are its parameters, with a `warmup` and the target `weights` decided at each close, which trade at the next open ([D049](docs/DECISIONS.md#d049-strategies-outside-the-registry)). Save this one as `above_average.py` and run `uv run python above_average.py`:

```python
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from backtest_lab.data.store import connect, load_prices
from backtest_lab.engine.backtest import Costs, Orders
from backtest_lab.engine.metrics import summarize
from backtest_lab.strategies import MarketData, check_no_lookahead, run_strategy


@dataclass(frozen=True)
class AboveAverage:
    """Long while the close is above its moving average, with a stop-loss under the entry."""

    ticker: str = "XYZ"
    days: int = 100
    stop: float = 0.03

    @property
    def warmup(self) -> int:
        return self.days - 1

    def weights(self, data: MarketData) -> pd.DataFrame:
        close = data.prices.close[[self.ticker]]
        average = close.rolling(self.days).mean()
        return (close > average).astype(float).where(average.notna())

    def orders(self, data: MarketData) -> Orders:
        return Orders(stop_loss=data.prices.close[[self.ticker]] * 0 + self.stop)  # every row


data = MarketData(load_prices(connect(Path("data/raw")), ["XYZ"]))

if __name__ == "__main__":
    check_no_lookahead(AboveAverage(), data)  # an error if a close's weights read later prices
    result = run_strategy(AboveAverage(), data, Costs())  # 1 bp fees and 5 bps slippage a side
    metrics = pd.DataFrame([summarize(result.returns[result.start :])])
    for table in (metrics, result.trades.tail(3)):
        print(table.to_string(index=False, float_format="%.3f"))
    (1 + result.returns).cumprod().plot().figure.savefig("equity.png")  # needs matplotlib
```

It draws the equity curve in `equity.png` and prints:

```text
 cagr  annual_volatility  sharpe  sortino  max_drawdown  calmar
0.032              0.120   0.322    0.471        -0.206   0.155
ticker direction      entry  entry_price       exit  exit_price  days  return  profit      reason
   XYZ      long 2025-03-07      218.270 2025-03-10     217.070     1  -0.007  -0.009      signal
   XYZ      long 2025-03-11      221.400 2025-03-19     214.758     6  -0.031  -0.040        stop
   XYZ      long 2025-08-22      181.010 2025-09-01     183.310     6   0.012   0.015 end of data
```

- A row of `trades` runs from the fill that opens a position to the one that closes or turns it. Its return, over the value bought, and its profit, over the starting capital, are after costs ([D067](docs/DECISIONS.md#d067-a-table-of-trades)).
- After the first full row of weights, a row empty in every column holds the shares, so a monthly rebalance sets its targets on the first close of each month alone ([D066](docs/DECISIONS.md#d066-an-empty-row-of-weights-holds-the-shares)).
- `Orders` takes `stop_loss` and `take_profit` as fractions of the entry price, each row for the next day only; after an exit the ticker stays flat until its target is zero or on the other side ([D065](docs/DECISIONS.md#d065-stop-loss-and-take-profit-from-the-entry-price)). Its `limit` and `stop` give the price at which a close's target fills on the next day, or expires ([D057](docs/DECISIONS.md#d057-limit-and-stop-orders)). Order prices, like signals, are multiples of adjusted prices.

## Search its parameters

Save this beside it as `search.py` and run it the same way:

```python
from pathlib import Path

from above_average import AboveAverage, data
from backtest_lab.validation.ledger import Ledger
from backtest_lab.validation.report import build_report, buy_and_hold
from backtest_lab.validation.search import Grid, run_grid
from backtest_lab.validation.snooping import compare

if __name__ == "__main__":  # the search's worker processes import this file
    grid = Grid.of({"days": [50, 100, 150, 200], "stop": [0.02, 0.03, 0.05]})
    trials = run_grid(AboveAverage, grid, data, ledger=Ledger(Path("ledger")))
    print(build_report(trials, data, "XYZ").overall.summary)

    held = buy_and_hold("XYZ", data, trials.costs)[trials.returns.index].to_numpy()
    tests = compare(trials.returns.to_numpy(), held, mean_block=10, reps=10_000, seed=0)
    for criterion, test in tests.items():  # at most 0.05: some setting beats buy and hold
        print(f"{criterion}: p-value {test.spa.consistent:.3f}")
```

A report needs at least 1,512 trading days, six years, that all of a grid's settings share. `run_grid` warns before it runs when the grid leaves fewer. The last four lines answer whether any setting beats buy and hold, with p-values that allow for the size of the grid ([METHODS.md](docs/METHODS.md#8-data-snooping-tests-against-a-benchmark-reality-check-spa-and-stepm)). Before any trial runs, `run_grid` also puts the grid's first and last settings through `check_no_lookahead`, which recomputes the weights and order prices of up to 20 closes on the data known then. A look-ahead that shows only in other settings or at other closes passes, and a strategy whose numbers depend on how many rows it gets fails ([D064](docs/DECISIONS.md#d064-a-search-checks-its-first-and-last-settings-for-look-ahead)). In a notebook the trials run in the calling process, with a warning, since worker processes import the class from a file.

The ledger keeps each grid's trials, and a report counts every grid run in it on the same dates, so the deflated Sharpe ratio and PBO account for all of them; without a ledger, a report counts its own grid and says so ([D055](docs/DECISIONS.md#d055-grids-run-with-run_grid-count-each-other-through-a-ledger)). Keep one ledger per study. A grid run again counts once while its returns repeat, and again once a change to the code changes them. `ledger.load(id)` reloads a grid for another report. Deleting a grid's directory keeps its line in `ledger/sweeps.jsonl`, so later reports name the trials they may no longer count.

Tests and checks:

```bash
uv sync --group notebook && uv run python notebooks/run.py --check
uv run pytest && uv run ruff check . && uv run mypy
cd web && npm test && npm run build && npx playwright install chromium && npm run e2e
```

## Limits

- Passing the overfitting checks says the selected Sharpe ratio is above zero and unlikely to be a product of the search alone. In a market that rose over the sample, a long-only setting with no timing ability often comes out borderline or passing.
- Whether a result beats buy and hold is a separate question that no check tests; `compare` does, as shown above. Each report shows that comparison as descriptive figures, outside the verdict.
- The momentum search is a simplified time-series momentum: fully long after a positive trailing total return and short or flat after a negative one, decided every day, without the volatility scaling, excess returns and monthly rebalancing of Moskowitz, Ooi & Pedersen (2012). The demo trades SPY only. The individual stocks in the data were chosen because they exist today: survivorship bias ([D009](docs/DECISIONS.md#d009-instrument-universe)). Macro data is the latest revised vintage ([D010](docs/DECISIONS.md#d010-macro-publication-lag-and-revisions)).
- Cash earns nothing by default. `MarketData.with_cash_rate` and a sweep's `cash_rate` set a daily rate or the 3-month Treasury rate of each day (`"DGS3MO"`), which reports record ([D015](docs/DECISIONS.md#d015-cash-shorting-and-leverage), [D051](docs/DECISIONS.md#d051-interest-on-cash), [D052](docs/DECISIONS.md#d052-cash-at-the-3-month-treasury-rate-of-each-day)). Shorts pay 25 bps a year on their value by default, the cost to borrow D'Avolio (2002) finds across a lender's loans; `Costs(borrow_bps=...)` and a request's `costs.borrow_bps` set one rate or a rate for each ticker shorted. The registered studies pay none ([D056](docs/DECISIONS.md#d056-shorts-pay-a-borrow-fee)).
- Strategies do not see their fills: targets and order prices come from the data alone, and only a stop-loss or take-profit is measured from an entry's fill, on total-return adjusted prices, so a dividend never triggers one. The flag that keeps a ticker flat after an exit, and each position's entry price, carry across days with NaN distances and across walk-forward folds, except into a fold that takes over its setting's positions: another can start flat after an exit in the fold before, even if its trial sets no distances ([D065](docs/DECISIONS.md#d065-stop-loss-and-take-profit-from-the-entry-price)).
- Runs with stop-loss or take-profit distances are slower, since the days after an exit are stepped one by one, and so are the days that hold shares over empty rows in a run with any orders: 20 tickers rebalanced monthly over 8,500 days take about 0.5 s with a stop-loss and 0.03 s without orders ([D066](docs/DECISIONS.md#d066-an-empty-row-of-weights-holds-the-shares)).

For research and education only. Not investment advice. MIT licence.
