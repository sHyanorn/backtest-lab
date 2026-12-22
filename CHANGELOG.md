# Changelog

All notable changes to this project are listed here, in the form of [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow [Semantic Versioning](https://semver.org/). Each line names its commits.

## [Unreleased]

### Changed

- A row of weights that is NaN in every column, after the first full row, holds the shares, so weights set on month ends only trade once a month, where 0.1.0 and 0.2.0 went flat for every such row without a word. A row with some NaN and the rows before the first full one stay flat. Write 0 to be flat. Grids whose weights have such rows must be run again, since a ledger of earlier sweeps mixes the two rules. The registered strategies have none and give the results they gave. A walk-forward window that starts between two rebalances takes over the positions of its own setting (D066)
- `run_grid` warns before it runs when its trials will share fewer days than the 1,512 a report needs, where `build_report` said so once every trial had run (D064)
- An install of main reports version 0.3.0.dev0, where it reported 0.2.0 though it holds changes 0.2.0 lacks
- Macro series come from the sources FRED republishes, which need no key: DGS3MO, DGS10 and DFF from the Federal Reserve Board's H.15 download, and CPIAUCSL and UNRATE from version 1 of the BLS API, with FRED's values and publication dates (D062, D063)
- A backtest with orders steps day by day only through the days on which an order acts, with the same results, so a grid with orders takes 1.0 to 2.4 times as long as without, where it took 6.5 to 11 times (D061)

### Added

- Limit and stop orders: a strategy's `orders` method returns `Orders(limit=..., stop=...)`, prices at which the targets of each close fill inside the next bar or leave the position as it is; a limit and a stop on one target are a bracket. Searches, walk-forward analysis, the post hoc analysis and the API's backtests use them, and `Prices` has `high` and `low` (D057)
- Stop-loss and take-profit: `Orders(stop_loss=..., take_profit=...)` exits a position at a distance from its entry price, at the open when the open is through it, after which the ticker stays flat until its target is zero or on the other side (D065)
- `Result.trades`, a table with a row per trade: ticker, direction, entry and exit date and price, days held, return and profit after costs, and why it ended, with the trades that open and close on one day; `Result.at_close` has the weights at each close (D067)
- A CSV import takes the files yfinance's `Ticker.history()` writes and files with an `Adj Close` column as they are, adjusting the prices by it: names in any case, dates with a time of 00:00 and a zone. `yf.download`'s header over two rows, a time other than 00:00, and prices that move by a split's ratio on its day are refused with a message that says what to change (D050)
- The release workflow also starts by hand on GitHub's Actions page: on main it releases the version of this file's newest section and makes its tag, once CI is green on that commit; on another branch it checks and builds the same and publishes nothing (D068)

### Fixed

- `Ledger.load` and `Trials.load` take the class of a strategy outside the registry, so its saved trials can be reported again, and refuse a class of another name; without the class, the report stopped with "unknown strategy" and did not say what to pass (D055)
- Python exits after a search is cancelled or interrupted, where it could wait forever at exit once a worker was terminated while it sent a result (D017)
- `run_grid` stops before any trial runs when its first or last setting gives other weights or order prices at a close once the data end there, checking up to 20 closes where they change and naming the earliest of those that differs, where a strategy outside the registry that read later prices got a report as if it did not (D064)
- A CSV import of a file named for a ticker that `data.update` fetches, such as `SPY.csv`, gives a warning that the next update replaces its prices with Yahoo's, where it gave none (D050)
- A CSV import gives a gap warning for each trading day of the prices already stored on which a file has no bar, and with none stored for each weekday in a run of three or more without one, as a gap of that file alone, where a single file missing up to 21 trading days gave none (D050)
- `data.update.run` sends its BLS queries again when it runs a second time in one process, as in a notebook, where it reused the answers and failures of the first run (D063)
- A BLS query of 10 past years that answers a series with no rows fails, naming the series and the years, where the update dropped those years from the series and reported success (D063)
- `validation.demo` and `validation.posthoc` need `--out`, where they wrote to `results/demo` and `results/posthoc` by default and so over the registered and quoted results (D032)
- `data.update --csv` prints every warning with the errors, naming the check, the ticker and the date, where it printed only the count of warnings, so an unadjusted split's jump went unseen (D050)
- A CSV import stores no file if any file has an error or cannot be written, where it stored files that failed a check of D011; a file that ends before the others gives a warning; nan and inf are refused as an empty field is, and a missing file, or a field over the csv module's 131072 characters, is named with its file where a traceback was printed (D050)
- A macro series fails at once, naming the series and the host, when its download answers 403 or the BLS API answers that its daily limit is reached, and the update carries on with the other series; other errors are retried for 30 s, a BLS query once in a run, and requests name the project in their user agent (D058, D062, D063)

## [0.2.0] - 2026-12-19

Changes since 0.1.0.

### Added

- Cash at the 3-month Treasury rate of each day: `MarketData.with_cash_rate` and the `cash_rate` of a backtest or sweep request take a daily rate or `"DGS3MO"`, with which each night earns the newest yield published by its close; `Prices.cash_rate` also takes one rate per price date (0fe1b75; D052)
- A release page for each version tag, with this file's section as its notes and the wheel and source archive attached (e506351)
- Shorts pay a borrow fee, 25 bps a year by default (D'Avolio, 2002): `Costs(borrow_bps=...)` and a request's `costs.borrow_bps` take one rate or a rate for each ticker shorted, and the sweep form has a field for it. Each night's fee is `Result.borrow`, a backtest through the API reports `annual_borrow` and the dashboard states the rate (e85ab98; D056)
- `run_grid(..., ledger=Ledger(path))` records each grid's trials, and a report counts every other grid in the ledger, so a library user's deflated Sharpe ratio and PBO count all the grids of a study; a grid run again counts once while its returns repeat, and `Ledger.load` reloads one (72a72ae, dde44c0; D055)

### Changed

- `trials.json` and reports record the cash rate and the dashboard states what cash earned; files written before record no rate and read as 0. A report refuses data whose cash rate differs from its trials', and a sweep's report counts earlier sweeps that differ only in the rate as other trials (0fe1b75; D052)
- The PBO and DSR summaries always say what N covers: this sweep alone without a ledger, or each other sweep counted, and name the sweeps that share too few days and those whose deleted results could have counted. Through the API too, a configuration run again counts once only when its returns are bit-identical on the dates both cover. `build_report` takes `others`, an `OtherSweeps`, in place of `earlier`. The API keeps a sweep's row when its directory is deleted, and its report endpoint answers 404 (72a72ae, dde44c0; D055)
- Every short strategy returns less than in 0.1.0, which charged no borrow fee. `trials.json`, ledger lines and reports record the rate, and reports have `schema_version` 1.3; anything written before reads as 0, and another rate is another configuration. The registered studies set it to 0 (e85ab98; D056)
- Needs Python 3.12 or later, where 0.1.0 needed 3.14, and PSR and DSR give the same digits on every supported version of one platform; CI runs the lint, the tests and the notebook check on 3.12, 3.13 and 3.14, and the release installs the wheel on each (e8c397f, e873c2e, f32dadd; D054)

### Fixed

- `run_grid` runs a strategy class that worker processes cannot load, such as one defined in a notebook or with `python -c`, in the calling process and warns that it does; 0.1.0 stopped with BrokenProcessPool unless `processes=1` was passed (af377f4; D053)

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
