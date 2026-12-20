# backtest-lab

[![CI](https://github.com/sHyanorn/backtest-lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/sHyanorn/backtest-lab/actions/workflows/ci.yml?query=branch%3Amain)

A backtesting platform that tests whether a strategy is probably overfit. It runs a parameter search, then judges the winner with eight checks, among them walk-forward analysis, purged cross-validation, the probability of backtest overfitting (PBO) and the deflated Sharpe ratio (DSR). In three searches on SPY, registered before any strategy was run on real data, a random-signal control still found a winner with a positive Sharpe ratio, and it failed 6 of 8 checks. The moving-average and momentum searches came out borderline. The checks do not test timing ability, and none tests whether a result beats buy and hold. A separate study, registered before its runs, tests both grids against buy and hold on samples they never saw.

**Dashboard: [shyanorn.github.io/backtest-lab](https://shyanorn.github.io/backtest-lab/)**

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

## Install

Needs Python 3.12 or later.

```bash
pip install "git+https://github.com/sHyanorn/backtest-lab"
```

The latest release, 0.2.0, has no tag yet, so this installs main.

The package holds the data pipeline, the engine and the search with its checks, and the API; the dashboard and the registered results are in the repository. The commands below, run from a clone, are for development and the dashboard.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and Node 22.12 or later. The API and the dev server each keep a terminal busy.

```bash
uv sync
uv run python -m backtest_lab.data.update            # prices and macro data into data/, not committed; twice a day at most, as BLS answers about 25 queries a day from one address and a run asks 8 (9 from 2027)
uv run uvicorn backtest_lab.api.main:app --host 127.0.0.1
cd web && npm ci && npm run dev                      # http://localhost:5173
```

With the API running, the dashboard adds a Custom sweep view that runs a parameter search and renders its report, which also counts the trials of earlier sweeps on the same data ([D048](docs/DECISIONS.md#d048-a-sweeps-report-counts-earlier-sweeps-on-the-same-data)). Without it, the dashboard shows the committed results, as the public site does. The registered results in `results/demo/` are not regenerated ([D032](docs/DECISIONS.md#d032-the-demo-results-stay-frozen-the-weekly-workflow-only-updates-data)); to rerun the searches into another directory:

```bash
uv run python -m backtest_lab.validation.demo --out /tmp/rerun
```

To use prices of your own, put each ticker's in a CSV file named after it, with a header row naming the columns `date`, `open`, `high`, `low`, `close` and optionally `volume`, then one row per trading day, oldest first, dates as YYYY-MM-DD and prices adjusted for splits and dividends. The import runs the same quality checks as fetched prices, printing each warning and error with its ticker and date, and refuses a file that breaks the format, naming its row and what was expected; if any file has an error, no file of the import is stored, though a file that ends before the others, such as a delisted stock's, only gives a warning ([D050](docs/DECISIONS.md#d050-prices-from-a-csv-file)). A file named for a ticker that `data.update` fetches, such as `SPY.csv`, is stored with a warning, as the next update replaces its prices with Yahoo's. A restarted API offers the new tickers:

```bash
uv run python -m backtest_lab.data.update --csv XYZ.csv   # XYZ into data/
```

A search also takes a strategy of your own, written like those in `src/backtest_lab/strategies/`: a frozen dataclass whose fields are the parameters, with a `warmup` and the target `weights` decided at each close ([D049](docs/DECISIONS.md#d049-strategies-outside-the-registry)). Before any trial runs, `run_grid` recomputes the grid's first and last settings on the data known at up to 20 closes where the weights or an order price change, spread from the first such close to the last, and stops with an error naming the earliest of those closes at which the weights or order prices differ from those that all the data give ([D064](docs/DECISIONS.md#d064-a-search-checks-its-first-and-last-settings-for-look-ahead)). A look-ahead that shows only in settings other than those two, or only at closes between those it recomputes, passes the check. A strategy whose numbers depend on how many rows of data it gets, such as a moving average computed by FFT convolution, fails it even without a look-ahead. With prices in `data/`, save this as `above_average.py` and run `uv run python above_average.py`:

```python
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from backtest_lab.data.store import connect, load_prices
from backtest_lab.strategies import MarketData
from backtest_lab.validation.ledger import Ledger
from backtest_lab.validation.report import build_report
from backtest_lab.validation.search import Grid, run_grid


@dataclass(frozen=True)
class AboveAverage:
    """Long while the close is above its moving average, flat otherwise."""

    ticker: str = "SPY"
    days: int = 200

    @property
    def warmup(self) -> int:
        return self.days - 1

    def weights(self, data: MarketData) -> pd.DataFrame:
        close = data.prices.close[self.ticker]
        average = close.rolling(self.days).mean()
        return (close > average).astype(float).where(average.notna()).to_frame(self.ticker)


if __name__ == "__main__":  # the search's worker processes import this file
    data = MarketData(load_prices(connect(Path("data/raw")), ["SPY"]))
    ledger = Ledger(Path("ledger"))  # every grid of this study
    trials = run_grid(AboveAverage, Grid.of({"days": [50, 100, 150, 200]}), data, ledger=ledger)
    print(build_report(trials, data, "SPY").overall.summary)
```

The ledger keeps each grid's trials, and a report counts every grid run in it on the same dates, so the deflated Sharpe ratio and PBO account for all of them; without a ledger, a report counts its own grid and says so ([D055](docs/DECISIONS.md#d055-grids-run-with-run_grid-count-each-other-through-a-ledger)). Keep one ledger per study: grids of another study in it only make N larger. A grid run again counts once while its returns repeat, and again once a change to the code changes them. `ledger.load(id)` reloads a grid for another report. Deleting a grid's directory keeps its line in `ledger/sweeps.jsonl`, so later reports name the trials they may no longer count; deleting the ledger starts the count again.

In a notebook, `run_grid` runs the trials in the calling process and warns that it does, since worker processes import the class from a file.

A strategy can also trade at limit and stop prices with an `orders` method. Orders came after 0.2.0. The method returns `Orders(limit=..., stop=...)`, frames laid out like the weights that give, for the target of each close, the price at which it fills on the next day; NaN trades at the open ([D057](docs/DECISIONS.md#d057-limit-and-stop-orders)). A buy limit fills when the day's low reaches it, at the limit or a lower open; a buy stop fills when the high reaches it, at the stop or a higher open; sells mirror this. An order that does not fill expires at that day's close and the position keeps its shares; if the targets that did fill would then take gross exposure above `max_leverage`, the run stops with an error naming the day. A limit and a stop on one target are a bracket in which the stop counts first when the bar reaches both; in backtesting.py the same pair makes a stop-limit order, which this engine does not have. Fees and slippage are paid on the notional at the fill price. Added to `AboveAverage`, with `Orders` imported from `backtest_lab.engine.backtest`, this method enters only at 0.5% under the last close:

```python
    def orders(self, data: MarketData) -> Orders:
        close = data.prices.close[[self.ticker]]
        return Orders(limit=(close * 0.995).where(self.weights(data) > 0))
```

The limit is on every day whose target is long, and it acts only while the strategy is flat, as an entry; a day whose target is flat has no price, so the exit trades at the open. Order prices, like signals, are multiples of adjusted prices, since back-adjustment rescales history. Orders need each day's high and low, which `load_prices` gives.

`Orders` also takes `stop_loss` and `take_profit`, frames laid out the same way that give at each close a distance for the positions held on the next day, as a fraction of the entry price; NaN sets none ([D065](docs/DECISIONS.md#d065-stop-loss-and-take-profit-from-the-entry-price)). A distance on a row covers the next day only, so a stop meant for the life of a position is set on every row it is held. The entry price is the fill, before costs, of the trade that opened the position from zero or from the other side, and resizing keeps it. A long exits in full at the entry price times 1 - stop_loss or 1 + take_profit, a short at 1 + stop_loss or 1 - take_profit: at the open when the open is through either, else where the bar reaches one, the stop-loss first. A position entered at the open is checked from that bar and one filled inside the bar from the next, and inside a bar the levels come before the target's own limit or stop. The exit pays fees and slippage on its notional at its price. After an exit the ticker stays flat until its target is zero or on the other side. A target of zero re-arms it: the next nonzero target trades as any target does, here through the entry limit. A target on the other side trades at once, at the next open or through its order. A target that changes size but keeps its side stays flat. This method keeps the entry limit and exits 5% under the fill or 10% over it:

```python
    def orders(self, data: MarketData) -> Orders:
        close = data.prices.close[[self.ticker]]
        return Orders(
            limit=(close * 0.995).where(self.weights(data) > 0),
            stop_loss=close * 0 + 0.05,  # on every row, since a distance covers one day
            take_profit=close * 0 + 0.10,
        )
```

Tests and checks:

```bash
uv sync --group notebook
uv run pytest
uv run ruff check . && uv run mypy
uv run python notebooks/run.py --check
cd web && npm test && npm run build
npx playwright install chromium && npm run e2e
```

## Limits

- Passing the overfitting checks says the selected Sharpe ratio is above zero and unlikely to be a product of the search alone. In a market that rose over the sample, a long-only setting with no timing ability often comes out borderline or passing.
- Whether a result beats buy and hold is a separate question that no check tests. Each report shows that comparison as descriptive figures, outside the verdict.
- The momentum search is a simplified time-series momentum: fully long after a positive trailing total return and short or flat after a negative one, decided every day, without the volatility scaling, excess returns and monthly rebalancing of Moskowitz, Ooi & Pedersen (2012).
- The tests against buy and hold are unlikely to find small true differences; their two limits are stated with the results above.
- The demo trades SPY only. The individual stocks in the data were chosen because they exist today: survivorship bias ([D009](docs/DECISIONS.md#d009-instrument-universe)).
- Cash earns nothing by default. `MarketData.with_cash_rate` and a sweep's `cash_rate` set a daily rate or the 3-month Treasury rate of each day (`"DGS3MO"`), which reports record ([D015](docs/DECISIONS.md#d015-cash-shorting-and-leverage), [D051](docs/DECISIONS.md#d051-interest-on-cash), [D052](docs/DECISIONS.md#d052-cash-at-the-3-month-treasury-rate-of-each-day)).
- Shorts pay 25 bps a year on their value by default, the cost to borrow D'Avolio (2002) finds across a lender's loans; `Costs(borrow_bps=...)` and a request's `costs.borrow_bps` set one rate or a rate for each ticker shorted. The registered studies pay none ([D056](docs/DECISIONS.md#d056-shorts-pay-a-borrow-fee)).
- Strategies do not see their fills: targets and order prices come from the data alone, and only a stop-loss or take-profit is measured from an entry's fill ([D065](docs/DECISIONS.md#d065-stop-loss-and-take-profit-from-the-entry-price)). Orders last one day ([D057](docs/DECISIONS.md#d057-limit-and-stop-orders)).
- Stop-loss and take-profit levels are measured on total-return adjusted prices, so a dividend never triggers one ([D065](docs/DECISIONS.md#d065-stop-loss-and-take-profit-from-the-entry-price)).
- The flag that keeps a ticker flat after an exit, and each position's entry price, carry across walk-forward folds and across days with NaN distances: a fold can start flat after an exit in the fold before, even if its trial sets no distances.
- Runs with stop-loss or take-profit distances are slower, since the days after an exit are stepped one by one.
- Macro data is the latest revised vintage ([D010](docs/DECISIONS.md#d010-macro-publication-lag-and-revisions)).
- The API has no authentication, so keep it on 127.0.0.1 ([D016](docs/DECISIONS.md#d016-api-scope-and-data)).

For research and education only. Not investment advice.

## Layout

`src/backtest_lab/` holds the data pipeline, the vectorized engine with costs and metrics, the example strategies, the parameter search with the overfitting checks, and a FastAPI service for local sweeps. `web/` is the React dashboard, `notebooks/` recomputes the registered demo, `results/` holds the registered and post hoc reports, and `docs/` the specification, methods, decisions and report format.

MIT licence.
