# Guide

The reference for testing a strategy of your own: first with the returns of any backtester, then with the package's own engine, in the order of use. The second part builds on `above_average.py` and `search.py` from the [README](../README.md#test-your-strategy); a D number names an entry of the [decision log](DECISIONS.md).

## Returns from any backtester

`backtest-lab report FILE` reads a CSV file with a header and a row per day, oldest first (D075).

- **The first column** is the date as YYYY-MM-DD, under any name. A time after it is cut off.
- **Every other column** is a setting you tried, with its daily returns after costs as fractions: 0.012 is 1.2%. Include the settings that did badly, since the checks measure how much of the best result the search itself explains. They count these columns and no others.
- **A setting that starts later** has empty fields until then. The report uses the days that all columns share, at least 1,512.
- **A day without a position** is a row of 0. Yearly figures are wrong in a file without these days.
- **Names** like `fast=10,slow=200`, one for every combination of the values, are read as parameters, and parameter sensitivity is judged. With other names the verdict is of the other seven checks.

| Option | Effect |
|---|---|
| `--benchmark COLUMN` | This column is the benchmark: it is no setting, and the report compares the best setting with it and gives [the p-values](#the-p-values) |
| `--percent` | 1.2 in the file is 1.2% |
| `--equity` | The file holds the values of an account. Add 1 to a running return that starts at 0, or 100 if it is in percent |
| `--days-per-year N` | Yearly figures count N days, 252 without the option. Use 365 for a market open every day. No verdict depends on it |
| `--json FILE` | Writes the whole report ([REPORT.md](REPORT.md)) |

A file that would give a wrong report is refused with a line that names the place, such as a repeated date, an empty field between two values or a daily return of -1 or less. So are values that do not fit the option given, such as an account without `--equity`, or growth factors, which need 1 subtracted (D076, D077). Returns as fractions that move by over 8% a day on average are refused as well: multiply them by 100 and add `--percent`.

A note above the verdict names what may be wrong, and the report stands if it is not: a column that moves over 10 times more or less than the middle one, a yearly return above 400%, accounts that start near 0 as a running return does, days left out (D078), or a setting with the name of a benchmark (D079).

Four mistakes can pass without a note, so compare the yearly return and volatility with what you expect:

- Returns of bond and bill funds in percent can be as small as fractions. A fund that earns 1% a year shows 170% without `--percent`.
- Fractions read with `--percent` are 100 times too small. 10% a year shows as 0.1%.
- A running return that stays above 0 can look like an account.
- Log returns look like simple ones. Convert them with `numpy.expm1` first.

In Python, `report_returns(frame, "SPY")` from `backtest_lab.validation.returns` takes a DataFrame with the dates as its index and gives [the report](#the-report). `percent`, `equity` and `days_per_year` are its arguments.

### From vectorbt, backtrader and backtesting.py

The three charge no costs until you set them. Each snippet follows a search over a fast and a slow average on `prices`, a DataFrame of daily bars. It leaves out the first 200 days, the longest warm-up, which the tools fill with zeros, and adds the prices as the benchmark, for `--benchmark hold`.

vectorbt 1.2.2, where `pf` is the search's `Portfolio`. `returns()` gives simple returns after its `fees` and `slippage`:

```python
returns = pf.returns()
names = returns.columns.names
returns.columns = [",".join(f"{n}={v}" for n, v in zip(names, c)) for c in returns.columns]
returns.assign(hold=prices["Close"].pct_change())[200:].to_csv("returns.csv")
```

backtrader 1.9.78.123, where `cerebro` has its `optstrategy` and has not run. `TimeReturn` gives simple returns after the broker's commission:

```python
cerebro.addanalyzer(bt.analyzers.TimeReturn, _name="daily")
returns = pd.DataFrame(
    {
        f"fast={run.p.fast},slow={run.p.slow}": run.analyzers.daily.get_analysis()
        for (run,) in cerebro.run()
    }
)
returns.assign(hold=prices["Close"].pct_change())[200:].to_csv("returns.csv")
```

backtesting.py 0.6.6, where `search` is the `Backtest`. It keeps an equity curve for each `run` and none for `optimize`, so run every setting, and report the file with `--equity`:

```python
equity = pd.DataFrame(
    {
        f"fast={fast},slow={slow}": search.run(fast=fast, slow=slow)["_equity_curve"]["Equity"]
        for fast in (5, 10, 20)
        for slow in (50, 100, 200)
    }
)
equity.assign(hold=prices["Close"])[200:].to_csv("returns.csv")
```

## Prices from a CSV file

`python -m backtest_lab.data.update --csv FILE...` stores each file's bars in `data/` under the ticker its name gives: `XYZ.csv` is XYZ.

- Files written by yfinance's `Ticker.history()` with its default settings have the format. Their last row has no close while the day is open, and is left out with a warning.
- Any other needs the columns date, open, high, low, close and optionally volume, in any order and case, then one row per trading day, oldest first, with the date as YYYY-MM-DD and plain numbers, without currency signs or thousands separators. Beyond these, `Adj Close` and yfinance's dividend and split columns, a column is refused.
- Prices must be adjusted for splits and dividends, or come with an `Adj Close` column to adjust them by. The warning of a jump names the split it may come from.
- Rows are days: a file of weekly or monthly bars is refused. Yearly figures count 252 rows a year, so prices with a bar on every day, such as BTC-USD, import with a warning: a CAGR of 45.8% shows as 29.7%, and volatility and Sharpe ratios are 1.2 times what a report shows. The verdicts and p-values stay the same.

The import runs the quality checks of fetched prices, prints each warning and error with its ticker and date, and stores nothing if a file has an error (D050).

Without `--csv`, `data.update` fetches Yahoo's prices for the nine ETFs and six stocks of D009, and macro data. Run it twice a day at most: BLS answers about 25 queries a day from one address, and a run asks 8 (9 from 2027). It replaces a ticker it fetches, such as SPY, with Yahoo's prices, even one you imported. Nothing in `data/` is committed. A running API offers new tickers after a restart.

## Weights

The README shows the shape of a strategy (D049). A weight is a fraction of the capital, a negative one is a short, and the sizes in a row add up to 1 at most (D015).

After the first full row of weights, a row empty in every column holds the shares, so a monthly rebalance sets its targets on the first close of each month alone (D066). Write 0 to be flat. True and False count as 1 and 0.

Save this as `one_backtest.py` beside `above_average.py` and run it for a single setting's figures:

```python
import pandas as pd

from above_average import AboveAverage, data
from backtest_lab.engine.backtest import Costs
from backtest_lab.engine.metrics import summarize
from backtest_lab.strategies import run_strategy

if __name__ == "__main__":
    result = run_strategy(AboveAverage(), data, Costs())  # 1 bp fees and 5 bps slippage a side
    metrics = pd.DataFrame([summarize(result.returns[result.start :])])
    print(metrics.to_string(index=False, float_format="%.3f"))
```

```text
 cagr  annual_volatility  sharpe  sortino  max_drawdown  calmar
0.031              0.120   0.317    0.463        -0.214   0.147
```

Strategies do not see their fills: targets and order prices come from the data alone, which are the daily open, high, low and close and the macro series, without volume.

## Orders

An `orders` method beside `weights` returns an `Orders` with any of four frames, one row per close:

| Field | Value | Effect on the next day |
|---|---|---|
| `limit`, `stop` | a price | that close's target fills at this price, or expires (D057) |
| `stop_loss`, `take_profit` | a fraction of the entry price | the position exits at this distance from its entry (D065) |

Order prices, like signals, are multiples of adjusted prices. Each row covers the next day only, so a stop-loss that always holds needs a value in every row. After such an exit the ticker stays flat until its target is zero or on the other side.

Distances are measured from an entry's fill on total-return adjusted prices, so a dividend never triggers one. The flag that keeps a ticker flat after an exit, and each position's entry price, carry across days with NaN distances and across walk-forward folds, except into a fold that takes over its setting's positions: another can start flat after an exit in the fold before, even if its trial sets no distances (D065).

Save this as `with_stop.py` beside `above_average.py`:

```python
from dataclasses import dataclass

import pandas as pd

from above_average import AboveAverage, data
from backtest_lab.engine.backtest import Costs, Orders
from backtest_lab.engine.metrics import summarize
from backtest_lab.strategies import MarketData, check_no_lookahead, run_strategy


@dataclass(frozen=True)
class WithStop(AboveAverage):
    """AboveAverage with a stop-loss under the entry."""

    stop: float = 0.03

    def orders(self, data: MarketData) -> Orders:
        return Orders(stop_loss=data.prices.close[[self.ticker]] * 0 + self.stop)  # every row


if __name__ == "__main__":
    check_no_lookahead(WithStop(), data)  # an error if a close's weights read later prices
    result = run_strategy(WithStop(), data, Costs())
    metrics = pd.DataFrame([summarize(result.returns[result.start :])])
    for table in (metrics, result.trades.tail(3)):
        print(table.to_string(index=False, float_format="%.3f"))
    (1 + result.returns).cumprod().plot().figure.savefig("equity.png")  # pip install matplotlib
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

## The table of trades

A row of `result.trades` runs from the fill that opens a position to the one that closes or turns it. Its return, over the value bought, and its profit, over the starting capital, are after costs (D067).

## Costs, borrow fee and cash

`Costs(fee_bps=1, slippage_bps=5, borrow_bps=25)` are the defaults. Fees and slippage are per side. A search takes other costs as its fourth argument, `run_grid(AboveAverage, grid, data, Costs(fee_bps=2, slippage_bps=10))` with `Costs` from `backtest_lab.engine.backtest`, and its report uses them for buy and hold too.

- **Shorts** pay 25 bps a year on their value, the cost to borrow D'Avolio (2002) finds across a lender's loans. `Costs(borrow_bps=...)` and a request's `costs.borrow_bps` set one rate, or a rate for each ticker shorted. The registered studies pay none (D056).
- **Cash** earns nothing (D015). `MarketData.with_cash_rate` and a sweep's `cash_rate` set a daily rate, or with `"DGS3MO"` the 3-month Treasury rate of each day, which reports record (D051, D052). That needs the series in the data: run `data.update` without `--csv` once, then use `MarketData(load_prices(con, ["XYZ"]), {"DGS3MO": macro_series(con, "DGS3MO")})` with `con = connect(Path("data/raw"))`, all three from `backtest_lab.data.store`.

## The look-ahead check

`check_no_lookahead` recomputes the weights and order prices of up to 20 closes on the data known then, and raises an error if any differ. `run_grid` puts the grid's first and last settings through it before any trial runs. A look-ahead that shows only in other settings or at other closes passes, and a strategy whose numbers depend on how many rows it gets fails (D064).

The check cannot see into a signal computed outside `weights`, such as a file of predictions that `weights` reads. Make the forecast for a date from data up to that date's close, and fit the model that makes it on such data alone. A file that holds the next day's return passes every check.

## Searches

**Days.** `run_grid` warns before it runs when the grid leaves fewer days than a report needs, 1,512 that all its settings share (D064).

**Notebooks.** Worker processes import the strategy's class from a file, so one defined in a notebook runs its trials in the calling process, with a warning (D053).

**The ledger.** The deflated Sharpe ratio and PBO account for every grid run in the ledger on the same dates. Without a ledger, a report counts its own grid and says so (D055). The dashboard's sweeps count earlier sweeps on the same data in the same way (D048).

A study is one question asked of one set of prices, with every grid you try on the way to its answer. The bar of the deflated Sharpe ratio rises with the spread of the Sharpe ratios on the ledger, so a poor grid makes a good one harder to pass. Keep the grid on the ledger all the same if it was part of the search, and give another question a ledger of its own.

- A grid run again counts once while its returns repeat, and again once a change to the code changes them.
- `ledger.load(id, AboveAverage)` reloads a grid for another report; a built-in strategy run by its name needs no class. Classes are compared by name alone, so pass the code the grid was run with.
- Deleting a grid's directory keeps its line in `ledger/sweeps.jsonl`, so later reports name the trials they may no longer count.

**Speed.** Runs with stop-loss or take-profit distances are slower, since the days after an exit are stepped one by one, and so are the days that hold shares over empty rows in a run with any orders: 20 tickers rebalanced monthly over 8,500 days take about 0.5 s with a stop-loss and 0.03 s without orders (D066).

## The report

Each check has a title, a verdict and a sentence with its numbers. The verdicts `green`, `yellow` and `red` are pass, borderline and fail, and `not_assessable` marks a check with too few independent settings, which counts as borderline. Once `search.py` has run, save this as `checks.py` and run it:

```python
from pathlib import Path

from above_average import AboveAverage, data
from backtest_lab.validation.ledger import Ledger
from backtest_lab.validation.report import build_report

if __name__ == "__main__":
    trials = Ledger(Path("ledger")).load("1", AboveAverage)
    report = build_report(trials, data, "XYZ")
    for _, check in report.checks:
        print(f"{check.title}: {check.verdict}. {check.summary}")
    Path("report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
```

Its first two lines:

```text
Holdout split: red. Picked on the first 70% of the history, the best setting's Sharpe ratio went from 0.67 to -0.02 over the remaining 2.1 years.
Walk-forward analysis: red. Re-picking the best setting every 252 days on the previous 1260 days and trading it on the next period, it kept -34% of the in-sample return rate; the out-of-sample Sharpe ratio was -0.26.
```

When the probability of backtest overfitting alone is red or yellow, the summary says how often the best setting of one half of the history ranked in the lower half of the settings on the other. The settings may be equally good or equally lucky, and the p-values tell more.

The report also compares the selected setting with buy and hold as descriptive figures, outside the verdict. [REPORT.md](REPORT.md) describes every field of `report.json` and each verdict's thresholds.

### The p-values

`compare` tests a whole grid against buy and hold ([METHODS.md](METHODS.md#8-data-snooping-tests-against-a-benchmark-reality-check-spa-and-stepm)), and `search.py` prints its p-values for a grid of your own. They allow for the size of the grid. Your other grids and the use of two criteria are not counted. The dashboard has none, but stores each sweep's trials in `data/jobs`. This prints them for the newest sweep on SPY:

```python
from pathlib import Path

from backtest_lab.data.store import connect, load_prices
from backtest_lab.strategies import MarketData
from backtest_lab.validation.report import buy_and_hold
from backtest_lab.validation.search import Trials
from backtest_lab.validation.snooping import compare

newest = max(Path("data/jobs").glob("*/trials"), key=lambda path: path.stat().st_mtime)
trials = Trials.load(newest)
data = MarketData(load_prices(connect(Path("data/raw")), ["SPY"]))
held = buy_and_hold("SPY", data, trials.costs)[trials.returns.index].to_numpy()
tests = compare(trials.returns.to_numpy(), held, mean_block=10, reps=10_000, seed=0)
for criterion, test in tests.items():
    print(f"{criterion}: p-value {test.spa.consistent:.3f}")
```

### A strategy on several tickers

`build_report` takes one ticker for its descriptive figures, such as an index fund that holds the same market. For the p-values, hold what the strategy chooses from: an equal weight in each ticker that has a price. After `trials` in `search.py`:

```python
from backtest_lab.engine.backtest import run

priced = data.prices.close.notna()
equal = priced.div(priced.sum(axis=1), axis=0)
held = run(equal, data.prices, trials.costs).returns[trials.returns.index].to_numpy()
```

### What a pass takes

How often a search of 50 settings passes, by the true Sharpe ratio of its best setting after costs, in 200 simulated histories a cell:

| True Sharpe ratio | 6 years | 10 years | 25 years |
|---|---|---|---|
| 0 | 0%, 0% | 0%, 0% | 0%, 0% |
| 0.5 | 0%, 0% | 0%, 0% | 1%, 1% |
| 1 | 1.5%, 1.5% | 6%, 3% | 35.5%, 25% |
| 2 | 40.5%, 17% | 83.5%, 36% | 99%, 94.5% |
| 3 | 83%, 43.5% | 97.5%, 83.5% | 100%, 99.5% |

The first figure of each pair is for 25 unrelated signals, one of which moves the prices, each at 2 settings. The second is for that one signal, seen with noise, at 10 averaging spans and 5 thresholds. The prices of one ticker are made up, with fat tails, volatility that clusters and a drift worth a Sharpe ratio of 0.45, and the settings trade long and short at the default costs. Six years is the shortest history a report takes. [pass_rates.txt](pass_rates.txt) also has the shares that are borderline and that fail, and [pass_rates.py](pass_rates.py) is the simulation (D074).

## In the browser

From a clone, with [uv](https://docs.astral.sh/uv/) and Node 22.12 or later, the dashboard runs searches of the built-in strategies in its Custom sweep view:

```bash
uv sync
uv run python -m backtest_lab.data.update   # prices and macro data, twice a day at most
uv run uvicorn backtest_lab.api.main:app --host 127.0.0.1   # keeps this terminal busy
cd web && npm ci && npm run dev   # in another terminal: http://localhost:5173
```

The API has no authentication, so keep it on 127.0.0.1. Without it, the dashboard shows the committed results, as the public site does.
