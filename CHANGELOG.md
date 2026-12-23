# Changelog

All notable changes to this project are listed here, in the form of [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow [Semantic Versioning](https://semver.org/). Each line names its commits.

## [Unreleased]

## [0.3.0] - 2026-12-23

Verdicts and figures are those of 0.2.1.

### Added

- `backtest-lab report FILE` gives the report on the daily returns of any backtester: a CSV file with the date first and a column for each setting tried. `--benchmark` adds a comparison and p-values, `--percent` and `--equity` read other units, and `--days-per-year` counts markets open every day. `report_returns` does the same from a DataFrame. Files that would give a wrong report are refused with a line that names the place and says what a file may hold. Notes name a column in another unit, a yearly return that no fund or stock has, days left out and a benchmark read as a setting (8e95e6b, f4fc310, 4eb01ad, cac4768, 9af1dbc; D075 to D079)
- The guide has the lines that write the file from vectorbt, backtrader and backtesting.py (32d2f4f)

### Changed

- When the probability of backtest overfitting is the only check that is red or yellow, the report says in how many of the splits the best setting of one half ranked in the lower half on the other, where it said that picking the best setting added little. Verdicts are unchanged (9cb3bdc; D080)
- When a setting that never trades wins the holdout split, the report says that it has no Sharpe ratio to keep, where it said "went from undefined to undefined" (2d72633)
- The parts of a `Report` that returns alone cannot give, such as `costs`, `benchmark` and `checks.sensitivity`, can be `None` in its types. `build_report` still fills them all, and its reports are the same (9b772c8; D075)
- Importing `backtest_lab.strategies` no longer loads yfinance and DuckDB (1a1acdb)

## [0.2.1] - 2026-12-23

Results are those of 0.2.0 on the same versions of the dependencies.

### Changed

- The package takes a range of versions of each dependency, pandas from 2.2.3 on, where 0.2.0 needed one exact version of each. An install keeps the versions you have within the ranges (9b4a9ca; D070)
- When the probability of backtest overfitting is the only check that is red or yellow, the report says that picking the best setting added little over picking any of them, where it called the performance a likely artefact of the search. PBO is high as well when all settings are about equally good. The guide shows how to get the p-values the sentence names, for a sweep of the dashboard too. Verdicts are unchanged (93cedfd, e06f071; D071)
- The deflated Sharpe ratio's summary says when the settings differ by more than luck usually explains, which raises its bar, as a poor grid in the same ledger does, and states what luck alone would give, where it called the whole bar luck. The figures are unchanged (93cedfd, e06f071; D072)
- A CSV import refuses weekly and monthly bars, warns of prices with more than about 300 rows a year, such as BTC-USD, whose yearly figures come out too small, and names the split a jump may come from. A ticker with bars at weekends gives the others no gap warnings (7bec02f, 0b9a05b; D073)

### Added

- backtest-lab is on PyPI: `pip install backtest-lab` (376b43a; D069)
- The guide shows how often a search of 50 settings passes by the true Sharpe ratio of its best setting and the years of data, with the simulation beside it (45d2f12; D074)
- The guide shows how to set the costs of a search and what to hold as the benchmark of a strategy on several tickers, and says that a signal computed outside `weights` escapes the look-ahead check (f54a6ec)

### Fixed

- A CSV import takes the file yfinance's `Ticker.history()` writes while the day is open: its last row, which has no close, is left out with a warning, where the file was refused (7bec02f, 0b9a05b; D073)
- `build_report` takes a strategy whose weights are True and False, as `run_grid` does, where it stopped with a pandas error (625f8d7)
- The dashboard shows the reports of its Custom sweep view again, where 0.2.0 said "unsupported report format" of each (d18e4eb)

## [0.2.0] - 2026-12-23

Changes since 0.1.0. Those under Changed can alter your results or stop code and commands that worked with 0.1.0.

### Changed

- Shorts pay a borrow fee, 25 bps a year by default (D'Avolio, 2002), so every short strategy returns less than in 0.1.0; pass `Costs(borrow_bps=0)` for the results of 0.1.0. `borrow_bps` takes one rate or a rate for each ticker shorted, in `Costs`, in a request's `costs` and in the sweep form. `Result.borrow` is each night's fee, and a backtest through the API reports `annual_borrow` (e85ab98; D056)
- A row of weights that is NaN in every column, after the first full row, holds the shares, so weights set on month ends only trade once a month, where 0.1.0 went flat for every such row without a word. Write 0 to be flat, and run searches again whose weights have such rows. A row with some NaN and the rows before the first full one stay flat, and the built-in strategies have no such row. A walk-forward window that starts between two rebalances takes over the positions of its own setting (272ba85, 621b708, f92aed6, 0a5b899; D066)
- `run_grid` stops before any trial runs when its first or last setting gives other weights at a close once the data end there, at up to 20 closes where they change, since such a strategy reads later prices; 0.1.0 gave it a report as if it did not. A strategy must therefore give the same weights each time it runs on the same data (8a6a10c, 0182ca5; D064)
- `build_report` takes `others`, an `OtherSweeps`, in place of `earlier`. With a `Ledger` (below) leave it out: the report counts the ledger's other grids by itself (72a72ae, dde44c0; D055)
- `validation.demo` and `validation.posthoc` need `--out`, where they wrote to `results/demo` and `results/posthoc` by default and so over the registered and quoted results (05f3804, 2fd368b; D032)
- A CSV import stores no file if any of its files has an error, where it stored those that failed a price check, and nan and inf are refused as an empty field is. Correct the file it names, or leave it out (bcde55d, 1dcc526, 2af383b; D050)
- `trials.json` and reports record the cash rate and the borrow rate, and reports have `schema_version` 1.3. Files of 0.1.0 load and read as 0 for both. A report refuses data whose cash rate differs from its trials', and sweeps that differ only in one of these rates count as other trials (0fe1b75, e85ab98; D052, D056)
- The PBO and DSR summaries always say what N covers: this sweep alone, or each other sweep counted, with those that share too few days and those whose results were deleted. In the API a configuration run again counts once only when its returns are bit-identical on the dates both cover, and the report of a sweep whose results were deleted answers 404 (72a72ae, dde44c0; D055)
- Macro series come from the sources FRED republishes, without a key and with FRED's values and publication dates: DGS3MO, DGS10 and DFF from the Federal Reserve Board's H.15 download, CPIAUCSL and UNRATE from version 1 of the BLS API, whose daily limit allows about two updates. A series whose host refuses the download fails at once, naming the host, and the others go on (447af3f, a0bc99c, e00d8f5; D062, D063)

### Added

- Limit and stop orders: a strategy's `orders` method returns `Orders(limit=..., stop=...)`, prices at which the targets of each close fill inside the next bar or leave the position as it is; a limit and a stop on one target are a bracket. `Orders(stop_loss=..., take_profit=...)` exits a position at a distance from its entry price, after which the ticker stays flat until its target is zero or on the other side. Searches, walk-forward analysis, the post hoc analysis and the API's backtests use them, and `Prices` has `high` and `low` (99b00d7, 747941c, 3b7e53a; D057, D061, D065)
- `run_strategy` runs one setting of a strategy, and `Result.trades` is a table with a row per trade: ticker, direction, entry and exit date and price, days held, return and profit after costs, and why it ended; `Result.at_close` has the weights at each close (99b00d7, 14dd306; D067)
- `run_grid(..., ledger=Ledger(path))` records each grid's trials, and a report counts every other grid in the ledger, so your deflated Sharpe ratio and PBO count all the grids of a study; a grid run again counts once while its returns repeat, and `Ledger.load` reloads one (72a72ae, dde44c0, 6e5cd26; D055)
- Cash at the 3-month Treasury rate of each day: `MarketData.with_cash_rate` and the `cash_rate` of a backtest or sweep request take a daily rate or `"DGS3MO"`, with which each night earns the newest yield published by its close; `Prices.cash_rate` also takes one rate per price date, and the dashboard states what cash earned (0fe1b75; D052)
- A CSV import takes the files yfinance's `Ticker.history()` writes and files with an `Adj Close` column as they are, adjusting the prices by it. `yf.download`'s header over two rows, a time other than 00:00, and prices that move by a split's ratio on its day are refused with a message that says what to change (6a90c87, df091ff; D050)
- Python 3.12 and 3.13, where 0.1.0 needed 3.14; PSR and DSR give the same digits on every supported version of one platform (e8c397f, e873c2e, f32dadd; D054)
- `run_grid` warns before it runs when its trials will share fewer days than the 1,512 a report needs, where `build_report` said so once every trial had run (563ace2; D064)
- A release page for each version, with this file's section as its notes and the wheel and source archive attached (e506351; D068)

### Fixed

- `run_grid` runs a strategy class that worker processes cannot load, such as one defined in a notebook or with `python -c`, in the calling process and warns that it does; 0.1.0 stopped with BrokenProcessPool unless `processes=1` was passed (af377f4; D053)
- `Trials.load` takes the class of a strategy outside the registry, so its saved trials can be reported again, and refuses a class of another name; the report stopped with "unknown strategy" (6e5cd26; D055)
- Python exits after a search is cancelled or interrupted, where it could wait forever at exit once a worker was terminated while it sent a result (f52eadb; D017)
- `data.update --csv` prints every warning with the errors, naming the check, the ticker and the date, where it printed only the count of warnings, so an unadjusted split's jump went unseen. It now also warns of the trading days a file misses, of a file that ends before the others, and that the next `data.update` replaces the prices of a file named for a ticker it fetches, such as `SPY.csv` (df1a4df, f7ea55a, 2e9e9d8, 80c9bf1, 9db63f7; D050)

## [0.1.0] - 2026-12-18

The first release.

### Added

- Daily prices from Yahoo Finance and macro series from FRED in a local Parquet cache queried with DuckDB, updated incrementally; each macro value is dated by when it was published, and every update runs quality checks, warns about stale opens and reports each source that failed (5c3711e, ddd8bc1, 1818675, f30065a, 3b3f9c3, 9f61e90, 41f703d, 6008e72; D010, D011)
- `backtest_lab.data.update --csv FILE`, which imports prices of your own with the same checks (9497b06; D050), and `backtest_lab.data.french`, which fetches the daily Fama/French factors (de3e550)
- A vectorized engine with performance metrics: a signal at a close fills at the next open, fees and slippage are on by default, a market known only by its returns fills at the next close, capital outside positions can earn a daily rate, and tests catch look-ahead (a371aa4, 3023558, 776ca6c, 349ad00, e1cdbc2, 6e4dc3e, abcb62c, 116c779; D013, D014, D044, D051)
- Five example strategies: moving-average crossover, time-series momentum, mean reversion, rate rotation and a random-signal control (4877c36, e180a75; D027)
- A grid search in worker processes that stores the daily returns of every trial and can be cancelled, with categorical axes such as a seed; it takes a registered name or a strategy class of your own (6b2a74c, 3853e70, 320c07b, 8bf2909; D019, D023, D049)
- Eight overfitting checks of the selected setting: a holdout split, walk-forward analysis, purged and embargoed cross-validation, PBO by CSCV, the probabilistic and deflated Sharpe ratios, the minimum backtest length and parameter sensitivity (ab4d9a7, 4462036, 8f3e020, c4dfa2d, 6884500)
- The credibility report, with a JSON schema, verdicts on thresholds fixed in advance, two estimates of the independent trials and no PBO or DSR verdict below ten of them (a858528, d04f7a6, dcc779b, 0f4c60a; D022, D028, D041, D042)
- White's Reality Check, Hansen's SPA and StepM, which test settings against a benchmark (d573f2c)
- A local FastAPI service that lists the strategies, runs a backtest and runs sweeps in the background with progress and a report; a sweep's report counts the trials of earlier sweeps on the same data, and a second server on the same data directory refuses to start (2d1d93c, c2b53cd, 1d313fd, d080181, a34bad1, f95484e, 6a1fc13; D017, D040, D047, D048)
- A React dashboard of the reports with equity, drawdown, the sensitivity heatmap, each check and the post hoc analysis, published on GitHub Pages, and a Custom sweep view that runs against the local API (7bfd696, cd0de0a, c08d109, af8b0d1, c3f2ddb, dc241d9, 8e44f6d; D030, D031, D034)
- The registered results: three searches on SPY fixed before any strategy was run on real data, with their post hoc analysis and a notebook that recomputes their figures, and the tests against buy and hold on samples the grids never saw (c3118dc, 55ff6ff, b145e73, 6412b72, 02071f5, 194b269, 7e91cde; D021, D029, D043)
