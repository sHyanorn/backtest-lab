# Technical Decisions

## D001 Python for the engine, React for the dashboard
- Date: 2026-11-04
- Rationale: Python has a mature data and statistics ecosystem; the dashboard reuses front-end skills

## D002 Precomputed results for the public demo
- Date: 2026-11-04
- Rationale: GitHub Pages is free and stable, and visitors see results as soon as they open the page; avoids exposing a public server to abuse

## D003 Raw data is not committed
- Date: 2026-11-04
- Rationale: Data source terms usually prohibit redistribution; keeps the repository lightweight

## D004 Vectorized engine first
- Date: 2026-11-04
- Rationale: Parameter search needs a large number of backtests, and vectorization is much faster; an event-driven version is an optional point of comparison

## D005 Python 3.14
- Date: 2026-11-07
- Rationale: numpy, pandas, pyarrow, scipy and duckdb all ship 3.14 wheels; 3.15 is still in beta and 3.12 only receives security fixes
- Development stays on 3.14; the package also runs on 3.12 and 3.13 (D054)

## D006 Prices from yfinance, adjusted and unadjusted
- Date: 2026-11-07
- Rationale: Stooq CSV downloads have required a captcha-issued key since early 2026 (pandas-datareader issue #1012), which cannot run in CI. yfinance is called with `auto_adjust=False`; `Close` is split-adjusted and `Adj Close` also adjusts for dividends. Both are stored so adjustment consistency can be checked. Yahoo terms restrict redistribution, so raw data is not committed (D003)

## D007 FRED via fredgraph CSV, no API key
- Date: 2026-11-07
- Rationale: `fredgraph.csv?id=<series>` serves full history without a key, so neither CI nor local runs need secrets. The project has no secrets, so there is no `.env.example`

## D008 empyrical-reloaded for metric cross-checks
- Date: 2026-11-07
- Rationale: Maintained, small dependency footprint, works with pandas 3 on Python 3.14. quantstats gives the same values but pulls in plotting libraries. Used as a dev dependency only

## D009 Instrument universe
- Date: 2026-11-07
- ETFs: SPY, QQQ, IWM, EFA, EEM, TLT, IEF, SHY, GLD. Stocks: AAPL, MSFT, AMZN, JPM, XOM, JNJ. Macro: DGS10, DGS3MO, DFF, CPIAUCSL, UNRATE
- Rationale: Liquid instruments with long histories across equities, bonds and gold; the stocks span several sectors
- Limitation: the stocks were picked because they exist today and have long histories, which is survivorship bias. Results on them overstate what a strategy would have earned. The demo story uses the ETFs

## D010 Macro publication lag and revisions
- Date: 2026-11-07
- FRED dates are observation periods, so each value gets an `available_date`: daily rates (DGS10, DGS3MO, DFF) the next Federal Reserve business day, after the H.15 release (the Fed is closed on some days the stock market is open, such as Veterans Day); a monthly value (CPIAUCSL, UNRATE) for month M at the end of M+1. A signal generated after the close of day t and filled at the next open may use values whose `available_date` is on or before t
- Checked against ALFRED vintages at every month-end from 1998 to 2026: each monthly value was published by the end of M+1 except UNRATE for September 2025, delayed by the government shutdown to 2025-11-20, which is hard-coded. October 2025 was never published for either series
- Limitation: fredgraph serves the latest revised values, so even with the lag a backtest sees revised numbers. Measured against ALFRED vintages at 84 quarter-ends from 2005 to 2025, the first-release value differed from today's by a mean of 0.048 pp (max 0.20 pp) for UNRATE and 0.030 pp (max 0.13 pp) for CPI year-over-year inflation. Treasury and fed funds rates are not revised. The rotation strategy conditions on rates only, so this does not affect it; using CPI or UNRATE as signals would need ALFRED vintages

## D011 Data quality thresholds
- Date: 2026-11-07
- Errors (the update fails): missing or non-positive prices; open or close outside low-high by more than 1e-6 relative; a ticker whose last bar is older than the latest bar of any ticker; adjustment factor `Adj Close / Close` changing by more than 1e-5 on a day without a dividend, or its step on an ex-dividend day differing from `1 - D / Close[t-1]` by more than 1e-5. Across the full histories of the universe the largest factor deviation is 2.5e-6, so the tolerance leaves a 4x margin. A dividend step right after a missing bar cannot be checked and is a warning
- Warnings (logged for review): a daily log return whose robust z-score (median and 1.4826 x MAD) exceeds 10; a missing bar on a date when at least half of the tickers trading at the time have one; a macro series whose last observation is more than 7 days (daily) or 75 days (monthly) older than the latest price date. Over the universe a z-score of 10 flags 105 days in total, all real market events (1987, 2008, March 2020); a lower threshold would bury them in noise. Macro staleness is a warning because releases can legitimately pause, as in late 2025
- Basis: measured on Yahoo data on 2026-11-07

## D012 Weekly data update
- Date: 2026-11-07
- The `data` workflow runs on Saturdays and on demand. It fetches into an Actions cache, runs the quality checks and uploads the report. It fails if any fetch fails or any check errors, and only a successful run saves the cache. Nothing is committed and raw data is not uploaded (D003)
- GitHub evicts caches unused for 7 days, so a weekly run may refetch everything. A full fetch is one history request per ticker for 15 tickers, 1 s apart, plus 5 FRED downloads; it takes about 25 s. Each request retries 4 times with 2 to 16 s backoff before the run fails
- The incremental update refetches a ticker in full only when the last 10 cached rows change; a correction to an older dividend is picked up by the next full fetch (a cache miss, or `--full`)
- GitHub disables scheduled workflows after 60 days without repository activity; it has to be re-enabled from the Actions tab
- See also D032: the workflow never regenerates the registered demo results

## D013 Fills at the next open
- Date: 2026-11-08
- Target weights are decided at the close of day t and traded at the open of t+1. The return of t+1 is `(1 + overnight)(1 + intraday) - 1`: the previous positions, drifted with prices, earn the gap from close t to open t+1; the portfolio is then rebalanced to the target and earns open to close. Trading costs (D014) are taken at the open, between the two legs
- The portfolio is rebalanced to its targets every day, so it trades a little every day as prices drift. Only a single asset held at weight +1 does not drift; a short or partial position is resized as its price moves (a constant -1 short in SPY trades about 4 times a year, roughly 24 bps a year at default costs)
- Opens are adjusted with the same day's `Adj Close / Close` factor. Back-adjustment rescales all prices before a later dividend by one constant, so signals must be scale-invariant functions of prices (returns, ratios, crossovers, z-scores) to stay free of look-ahead
- Rationale: matches the hard rule that a signal fills no earlier than t+1, and the one-day information interval assumed in METHODS.md Section 3. Filling at the next close would add a day of delay for no extra realism
- Update (2026-12-19): a target with a limit or stop price fills inside the bar of t+1 at that price, or not at all (D057)
- Update (2026-12-22): a row of weights that is empty in every column holds the shares, so the portfolio is rebalanced only after rows that state targets (D066)

## D014 Transaction costs
- Date: 2026-11-08
- Costs are proportional to traded notional, `rate = (fee_bps + slippage_bps) / 1e4`, with defaults of 1 bp fees and 5 bps slippage per side. They are on by default; a zero-cost run is only a reference
- Turnover at an open is the sum of `|target - drifted weight|`, so building a position from cash costs `rate x gross exposure` and daily rebalancing of a multi-asset portfolio pays for its drift (D013)
- Rationale: commissions on liquid US ETFs and large caps are near zero; 5 bps covers the half-spread and impact at the open with room to spare

## D015 Cash, shorting and leverage
- Date: 2026-11-08
- Uninvested capital and short proceeds earn zero by default, consistent with `r_f = 0` in METHODS.md; a daily cash rate or the 3-month Treasury rate of each day can be set (D051, D052). Shorts pay a borrow fee, 25 bps a year by default (D056). Gross exposure is capped at 1 by default
- A day that loses 100% or more ends the backtest: its return is -1 and later returns are 0
- Limitation: the default of no interest on cash understates the returns of strategies that are often flat when rates are high

## D016 API scope and data
- Date: 2026-11-08
- The API is for local use. It has no authentication, so it is started with `--host 127.0.0.1` and must not be exposed to the internet; the public demo is the static dashboard (D002)
- At startup it loads every ticker and macro series in the local cache (a few MB). A request uses only the tickers it trades, plus the benchmark for a sweep, on the dates where at least one of them has a price, as if only those had been loaded; a date range then slices them. Macro series stay whole because strategies read them by publication date (D010). Without a cache, data endpoints return 503 and name the update command
- Requests reject unknown fields. Parameters are checked against the strategy's dataclass fields before any work: a value must have the field's type (an integer is accepted for a float), numbers must lie within +/-1,000,000, the strategy's own range checks apply, and each string parameter must name a ticker or a macro series in the cache, as its field declares. Failures return 422. Responses and reports state every parameter, defaults included. Costs default to D014 and must be non-negative
- Dependencies: fastapi and uvicorn at run time, httpx2 for the test client, which Starlette now requires in place of httpx
- See also D039 and D040

## D017 Parameter sweeps through the API
- Date: 2026-11-08
- A sweep is checked completely before it is queued: parameters as in D016, each given either as an axis or as fixed, the grid (D023), at least two and at most 500 trials, a benchmark ticker (by default the strategy's first ticker parameter when it is not an axis), and the sample length. The report settings are fixed at their defaults (D022, D024); a request cannot shorten the windows, so every report is judged on the same terms
- Length check: the number of dates in the range on which every traded ticker has a price, less one and less the longest warm-up in the grid, must reach `Settings.min_days` (1,512), or the request gets 422 with the estimate. The benchmark does not count, since buy and hold is flat before it lists. The estimate is an upper bound: publication lags can shorten the aligned sample further, and such a sweep fails when the report is built, with the same explanation
- One sweep runs at a time on a background thread. Its grid search uses a process pool, by default `min(CPUs available, 4)` workers (`BACKTEST_LAB_PROCESSES` overrides it), with the platform's start method: spawn on Windows and under `uvicorn --reload`, forkserver otherwise on Linux. At most 10 sweeps wait; further requests get 429
- Stopping the server, including a `--reload` restart or Ctrl+C, cancels the running sweep: its workers are terminated rather than left to finish, workers ignore Ctrl+C so the server decides, and the cancelled sweep is marked failed. Sweeps still waiting are kept (D040)
- Memory: CSCV evaluates 64 of its 12,870 combinations at a time; with T = 8,000 and S = 16 its peak was 64 MB for N = 500, 192 MB for 1,500 and 384 MB for 3,000, about 0.13 MB per trial, most of it two T x N arrays for the block variances. Each worker holds its own copy of the data and engine buffers, about 140 MB. A 500-trial sweep with four workers peaked at 381 MB for the server process (229 MB idle) on 8,300 days of synthetic prices, about as long as SPY since 1993, and 432 MB on 16,000 days, about as long as JNJ since 1962, plus the workers while trials run. The largest pre-registered grid has 128 trials
- Errors in a sweep: an expected limit (a `ValueError`, such as too few aligned days) is returned as its message; any other error is returned as its type only, with the traceback in the server log, so responses carry no local paths

## D018 Sweep state in SQLite
- Date: 2026-11-08
- Each sweep is a row in `data/jobs/jobs.sqlite3` (status, progress, timestamps, selected trial and verdict), and its results are files in `data/jobs/<id>/`: the trial matrix (D023) and `report.json`, which the report endpoint returns byte for byte. Ids are random UUIDs generated by the server; any other id is 404 before it is looked up or reaches a path
- Rationale: `uvicorn --reload` restarts the process on every code change, which would lose finished results kept in memory. SQLite is in the standard library and handles the single writer
- After a stop or restart, finished sweeps can still be read; the sweep that was running is marked failed and is not rerun, and sweeps that were waiting run after the next start (D040). One server per data directory: a second server on it exits at start, and so does a server started with `--workers` above 1 (D047)
- Nothing is deleted automatically. A 500-trial sweep stores about 41 MB for 34 years of SPY and 76 MB for 64 years. To free space, delete one `data/jobs/<id>/` directory and keep its row, so later reports name the trials they no longer count (D055); to start again, stop the server and delete `data/jobs/`, which also starts the count of earlier sweeps again

## D019 Categorical numeric grid axes
- Date: 2026-11-08
- A grid can list numeric axes as categorical, such as a random seed. Their values need not be ordered, and sensitivity compares a trial only with neighbours along ordered axes, so a categorical axis never supplies neighbours
- `trials.json` writes the list only when it is not empty, so files saved before this change load unchanged. The pre-registered demo (D021) keeps its configuration, in which `seed` is an ordered axis
- Rationale: adjacent seeds are unrelated, so treating them as neighbours gives a sensitivity verdict with no meaning
- A strategy marks such a parameter in its definition (the random-signal `seed`), `/api/strategies` reports it, and the dashboard's sweep form lists it under `categorical` when it is an axis. The dashboard's note that the seed sensitivity verdict is uninformative is shown for the registered 1.0 report only
- Limitation: a 1.1 report in which `seed` is still an ordered axis, from a sweep stored before the form sent `categorical` or from an API request without it, shows no such note while its sensitivity verdict is coloured from unrelated neighbours
- Limitation: the sweep form asks for increasing values on every numeric axis, categorical ones included; the API does not

## D020 Metrics return NaN in degenerate cases
- Date: 2026-11-08
- A standard deviation or downside deviation below 1e-12 counts as zero, and a ratio with a zero denominator is NaN; CAGR is NaN when final wealth is not positive (METHODS.md, Conventions and Section 1)
- empyrical-reloaded returns `inf`, or a large value from float noise in the standard deviation, for constant or all-positive series. An infinite Sharpe would rank first in parameter search and PBO, so the project uses NaN and treats it as Sharpe 0 in rankings. Cross-checks against empyrical (D008) cover non-degenerate series only

## D021 Pre-registered demo
- Date: 2026-11-08
- Fixed before any strategy was run on real data. Instrument SPY, sample 1993-01-29 to 2026-10-30, default costs (D014)
- Moving-average crossover: `fast` in {5, 10, 15, 20, 25, 30, 40, 50}, `slow` in {60, 80, 100, 120, 150, 180, 200, 250}, `allow_short` in {false, true}: 128 trials
- Robust comparison: time-series momentum, `lookback` in {42, 63, ..., 378} (step 21, 17 values), `allow_short` in {false, true}: 34 trials
- Random-signal control: random direction on SPY, `seed` 0 to 99, `hold` 5 days: 100 trials
- Settings: holdout f = 0.7; walk-forward rolling, IS 1260 and OOS 252 days; purged K-fold K = 10, h = ceil(0.01 T); CSCV S = 16; sensitivity radius 1, heatmap over (`fast`, `slow`) and over `lookback` for momentum
- Benchmark: SPY buy and hold on the same dates, a constant weight of 1 through the engine with default costs. The report gives its Sharpe, CAGR, maximum drawdown and volatility and the selected trial's differences from them. It is a reference only: it takes no part in any verdict and changes no test in METHODS.md
- Rationale: with r_f = 0 (D015) and the equity premium, a long-biased SPY strategy can look significant by holding the market. Passing the checks says the result is unlikely to come from the parameter search alone; beating buy and hold is a separate question, and the report keeps the two apart
- Expected in advance: both strategies may pass PSR and DSR because of the equity premium, and momentum may show a high PBO because its configurations have similar skill (METHODS.md Section 4). The configuration is not changed after the results are seen

## D022 Credibility report verdicts
- Date: 2026-11-08
- Retention (holdout OOS/IS Sharpe, walk-forward efficiency, purged CV test/train Sharpe): green when the ratio is at least 0.5 and OOS performance is positive; yellow when the ratio is below 0.5 and OOS is positive; red when OOS is not positive or the ratio is undefined. Basis: 50% is the commonly cited acceptance level for walk-forward efficiency (Pardo, 2008; the book text was not checked, see METHODS.md Section 2.2)
- PBO: green up to 0.10, yellow up to 0.30, red above. Green follows the paper's remark on investors sensitive to PBO below 1/10. Red is set from the null: for X = 0.01 `default_rng(seed).standard_normal((1000, 100))`, S = 16 and seeds 0 to 199, PBO had mean 0.488, standard deviation 0.153 and 5/10/25/50% quantiles 0.236/0.296/0.372/0.476; 89.5% of seeds were above 0.30, so a search with no skill is red about nine times in ten
- DSR and PSR(0): green from 0.95, yellow from 0.5, red below. A DSR below 0.5 means the selected Sharpe is below the expected best of N̂ skill-less trials
- MinBTL: red when the sample is shorter than MinBTL or the selected Sharpe is not positive, otherwise green. It is a necessary condition only, so there is no middle band
- Sensitivity retention: green from 0.75, yellow from 0.5, red below 0.5 or when the best Sharpe is not positive. A project convention; there is no published threshold
- Overall: the worst verdict among the checks
- Rationale: fixed before any real-data run so the thresholds cannot be fitted to the demo
- See also D037 and D041

## D023 Grid search and stored trials
- Date: 2026-11-08
- A grid is rectangular: every combination of its axis values, enumerated with the last axis fastest, and the trial number is the position in that order. Numeric axes must be strictly increasing so that sensitivity neighbours are adjacent values; bool and string axes are categorical. A grid with any invalid combination is rejected before work starts
- Trials run in a process pool. Each trial is a deterministic backtest of its parameters, and results are collected in grid order, so the output is identical for any number of processes. Market data and costs reach each worker once through the pool initializer, which works under the spawn start method used on Windows
- Storage is one directory per search: `returns.parquet` (T x N net daily returns from the first date all trials are live, one column per trial) and `trials.json` (strategy, grid, costs, cash rate (D052), sample dates and each trial's parameters and first live date). The API keeps one directory per sweep; the dashboard reads the report instead of the matrix. The stored matrix, its `format_version` and `Trials.load` are there so that a report's statistics can be recomputed from its inputs outside this code; the API and a ledger read stored matrices back only to count the other sweeps on the same data (D048, D055)
- A search takes a registered strategy's name or a strategy class (D049); stored trials record the registry name or the class name

## D024 Holdout and walk-forward defaults
- Date: 2026-11-08
- Holdout: the first 70% of the aligned rows are IS. Walk-forward: rolling windows of 1260 IS days (five years) and 252 OOS days (one year), which gives about 27 OOS windows on the demo sample
- The selected trials' target weights are stitched by OOS day, each taken from the close before that day, and run through the engine once. The first OOS window enters from cash, so it pays the entry cost; later windows pay only for parameter switches
- Rationale: no published default exists. Five years spans more than one market regime and yearly re-optimization is a common schedule; both were fixed before any real-data run (D021)

## D025 Purged K-fold settings
- Date: 2026-11-08
- K = 10 contiguous folds and embargo h = ceil(0.01 T), computed in integer arithmetic so that floating-point error cannot add a day
- Each row of the trial matrix is one daily return with information interval [t - 1, t]: the target is decided at close t - 1 and the return is marked to close t (D013). The span is a constant of the engine, `INFORMATION_SPAN`, which purged K-fold reads. With closed intervals each test fold loses one training row before it, and training resumes h + 1 rows after it
- In each fold the best trial is selected by Sharpe on the training rows taken together, which are not contiguous when the test fold is inside the sample. The CV score is the mean annualized test-fold Sharpe; a fold where the selected trial is flat counts as 0
- Rationale: ten folds of the demo sample are over three years each, long enough for a test-fold Sharpe ratio to mean something
- See also D036

## D026 Normal distribution from the standard library
- Date: 2026-11-08
- PSR, DSR, MinTRL and MinBTL need only the standard normal CDF and its inverse, taken from `statistics.NormalDist` (the inverse is Wichura's AS241 algorithm, accurate to double precision). Skewness and raw kurtosis are population moments computed with numpy, the definitions `scipy.stats.skew` and `scipy.stats.kurtosis(fisher=False)` use (METHODS.md, Conventions); a test checks them against pandas' bias-corrected estimates after converting those back
- Rationale: scipy would be a large dependency for two functions. The paper examples reproduce to the stated precision without it
- The average pairwise correlation skips degenerate trials and is 0 when fewer than two trials remain, so N-hat falls back to N, the conservative side

## D027 Random-signal control
- Date: 2026-11-08
- The control strategy is fully long or short one instrument, with the direction drawn at random every `hold` days from `default_rng(seed)`; a grid over seeds is a search with no skill by construction. Directions are drawn in date order, so a shorter sample gives a prefix of the same signal and there is no look-ahead
- Besides the matrix controls in METHODS.md, a test runs 50 seeds with `hold` 5 through the grid search and the engine on synthetic random-walk prices. Calibrated over 40 price paths, PBO had mean 0.487 and standard deviation 0.165, and the deflated Sharpe ratio of the best trial never exceeded 0.62. The test requires the mean PBO over 10 paths to lie in [0.33, 0.67], about three standard errors around 0.5, and every DSR to stay below 0.95
- Rationale: checks the whole pipeline, including costs and the engine's fills, against the property SPEC Section 8 states

## D028 Report format
- Date: 2026-11-08
- The report is defined by pydantic 2.14.3 models, and `docs/report.schema.json` is generated from them; a test keeps the committed schema in step. The API returns reports in this format and uses the same models in its responses, and the dashboard generates its types from the schema
- Undefined values are `null`; the models reject NaN and infinity, so a missing conversion fails loudly instead of producing invalid JSON. There is no timestamp, so the same inputs give the same bytes
- Equity and drawdown are weekly: equity at each week's last date and the deepest daily drawdown within the week, so the maximum drawdown survives downsampling. Values are rounded to 6 decimals
- Sensitivity needs an ordered axis with more than one value. A grid without one has no neighbourhood; its sensitivity check is yellow ("cannot be assessed"), the one case D022 does not cover. All pre-registered grids have such an axis (D021)
- Limitation: the dashboard labels that yellow verdict "Borderline", as it does any yellow check, although here it means the check could not be assessed. Its colour and its part in the overall verdict follow this decision
- Rationale: one source of truth for the format across the Python code, the API and the dashboard
- See also D033: the dashboard's types are generated from this schema
- See also D037 and D041

## D029 Demo conclusions follow the pre-registered results
- Date: 2026-11-08
- The demo story (SPEC.md Section 3) is told from the pre-registered results in `results/demo/`, produced with the configuration and thresholds of D021 and D022, which stay unchanged
- Analyses designed after seeing those results (the long-only half of each grid, the CSCV winners, the comparison with buy and hold in its deepest drawdowns) live in `backtest_lab.validation.posthoc` and `results/posthoc/`, and every place that shows them labels them post hoc (docs/DEMO.md)
- Rationale: choosing which subset or statistic to show after seeing the results is itself a selection, the effect this project measures. Labelling keeps confirmatory and exploratory evidence apart

## D030 Dashboard charts drawn as SVG with d3-scale and d3-shape
- Date: 2026-11-08
- The dashboard draws four chart forms: equity on a log scale with drawdown below it, columns (sensitivity over one axis, walk-forward windows, purged CV folds, the PBO logit histogram), a heat grid over two axes, and range bars. Each is a small React component on d3-scale and d3-shape; colours are CSS variables, so both themes come from one stylesheet
- Measured as the gzipped size of a minimal line chart bundled with esbuild: ECharts 6 with tree-shaken imports 176 kB, Recharts 3 71 kB, visx xychart 45 kB, uPlot 23 kB (canvas, no heat map), d3-scale with d3-shape 16 kB
- Every chart is keyboard focusable with a spoken readout and has a data table next to it. Verdicts pair a status colour with an icon and a word; the heat grid uses one blue ramp, or blue and red around zero when Sharpe ratios change sign

## D031 Static and local modes of the dashboard
- Date: 2026-11-08
- The production build, deployed to GitHub Pages, reads only the committed reports: Vite emits `results/demo/*.json` and `results/posthoc/long_only.json` as hashed assets and the page fetches them, so nothing is copied or regenerated
- The dev server (`npm run dev`) proxies `/api` to the local FastAPI service on 127.0.0.1:8000 (D016). When it answers, a Custom sweep view submits a sweep, polls its progress and renders the report with the same components. The view is loaded only when `import.meta.env.DEV` is true, so the static build contains no API code
- Costs default to D014 in the form. A report with both costs at zero is labelled a zero-cost reference in its header and verdict panel
- Rationale: the public demo stays free and needs no server (D002); custom searches remain possible for anyone who runs the project locally

## D032 The demo results stay frozen; the weekly workflow only updates data
- Date: 2026-11-08
- `results/demo` holds the reports produced once with the configuration of D021. They are not regenerated, by the weekly workflow or by hand; CI checks them against `results/demo/SHA256SUMS`, and the post hoc file the documents quote against `results/posthoc/SHA256SUMS`. The weekly `data` workflow (D012) fetches and checks data only
- Rationale: rerunning on newer data changes the sample, and so the numbers, after the conclusions were drawn from them. A pre-registered result has to stay the one that was registered; an analysis of newer data would be a new, separately labelled result
- Not done: a weekly rerun over the registered dates to detect revisions in Yahoo's history. It would need the raw data that is not committed (D003), and a difference would only say that the data changed
- Limitation: a rerun with D021's configuration differs from `results/demo` for two reasons at once, the prices the source serves today and the 1.1 report format (D041). The repository has no rerun of the full reports on the registered data that would separate the two
- Update (2026-11-14): `results/relative` is checked the same way, against `results/relative/SHA256SUMS`, and `results/posthoc/SHA256SUMS` also covers `relative_spy.json` (D043)

## D033 Dashboard types generated from the report schema
- Date: 2026-11-08
- `web/src/report.gen.ts` is generated from `docs/report.schema.json` with json-schema-to-typescript (`npm run gen:types`), and CI fails if the committed file differs. The loader accepts only `schema_version` 1.0 and checks the top-level sections before rendering
- Post hoc results have no schema (D029), so their type is written by hand and the loader requires `post_hoc: true`
- Rationale: one source of truth for the report format across the Python models, the API and the dashboard (D028)
- See also D041 and D052: the loader also accepts `schema_version` 1.1 and 1.2

## D034 Dashboard deployed to GitHub Pages by Actions
- Date: 2026-11-08
- The `pages` workflow builds `web/` with the base path `/<repository>/` and deploys it with `actions/upload-pages-artifact` and `actions/deploy-pages` after the `ci` workflow succeeds on a push to `main`, so a pushed commit that fails the tests, the browser checks or the frozen-results check (D032) is not deployed. A manual run deploys the branch it is started on without waiting for CI. The repository's Pages source must be set to GitHub Actions
- Views are addressed by the URL hash (`#/momentum`), so a static host needs no rewrite rules for links into the dashboard
- Rationale: GitHub Pages is free and serves the static build directly (D002); deploying from Actions keeps build output out of the repository

## D035 PBO estimator and the paper's Definition 2.2
- Date: 2026-11-08
- The code counts a combination as overfit when its logit is at most 0, the estimator ∫ f(λ) dλ over λ ≤ 0 of Bailey et al. (2017, Section 3.1). Their Definition 2.2 writes PBO with r̄ < N/2. Since ω̄ = r̄ / (N + 1), λ ≤ 0 means r̄ ≤ (N + 1) / 2, so for even N the two also differ at rank N/2 (λ = ln(N / (N + 2)) < 0): the estimator counts it and Definition 2.2 does not. Under the null that rank has probability 1/N. METHODS.md Section 4 states both differences
- A rerun of the registered searches reproduces the registered counts of 607, 1,590 and 3,853 of 12,870 combinations for the moving average, momentum and the random-signal control. Under Definition 2.2 the same trial matrices give 585, 1,393 and 3,748 (PBO 0.045, 0.108 and 0.291), with every verdict the same. The registered reports keep the estimator

## D036 Information interval of a daily return
- Date: 2026-11-08
- The return of row t spans the prices from close t - 1 to close t. Its overnight leg is earned by the position set from the target at close t - 2, its intraday leg by the target set at close t - 1 (D013). `INFORMATION_SPAN = 1` describes that price span: t0 in METHODS.md Section 3 is the first close of the return interval. The older target is a feature of the row, like a trailing indicator window, and the embargo is what covers features
- So the last in-sample and first out-of-sample returns share the target from close e - 2, which is set before the selection at close e - 1 and leaks nothing; and the span is a constant of the engine pinned by a test, not a value derived from engine settings
- On a rerun of the registered searches, a span of 2 makes the random-signal search select trial 51 instead of 55 in fold 4 and moves its CV Sharpe ratio from -0.331 to -0.326; the moving-average and momentum folds do not change. Every verdict is the same

## D037 Sensitivity without neighbours when the best Sharpe ratio is not positive
- Date: 2026-11-08
- D022 makes the sensitivity check red when the best Sharpe ratio is not positive, and D028 makes it yellow when the grid has no neighbourhood. When both hold, the check is yellow: the code tests for neighbours first
- The overall verdict is red in that case anyway: the selected trial is the best one, and MinBTL is red whenever its Sharpe ratio is not positive. All registered grids have neighbours

## D038 Stale-open warning
- Date: 2026-11-08
- A bar whose open equals the previous bar's close and also the day's high or low, each within the 1e-6 relative tolerance of D011, probably has a stale open: a fill there is a fill at the close that formed the signal (D013). The check changes no data and gives one warning per ticker with the number of such bars, the first and last of them and their count by decade
- Measured on Yahoo data on 2026-11-08 (bars to 2026-11-06): XOM 1,340, JNJ 1,255, JPM 674, AAPL 461, SHY 249, MSFT 201, SPY 24, EEM 17, IWM 13, AMZN 10, IEF 9, EFA 8, TLT 5, GLD 4, QQQ 3. Before 1990 the stocks' opens repeat the previous close wholesale (XOM and JNJ about 900 each from 1962 to 1979), a property of Yahoo's early data. SHY's 207 since 2010 are mostly genuine: its price often does not move from one day to the next
- Rationale: one warning per bar would bury the other warnings in thousands of entries. The registered demo is not rerun; how its verdicts respond to SPY's stale opens is in DEMO.md (post hoc)

## D039 Sweep dates come from the traded tickers
- Date: 2026-11-08
- A sweep runs on the dates where at least one traded ticker has a price, the dates `/api/backtests` uses for the same parameters. The benchmark is a column on those dates and adds none of its own. This replaces D016's rule that a sweep also keeps the benchmark's dates
- Rationale: with the benchmark's dates kept, a bar missing from the traded ticker became a NaN row, and each rolling indicator stayed NaN for a full window after it, so the strategy sat flat for up to `slow` or `lookback` days without an error and the sweep disagreed with `/api/backtests`. A benchmark missing a bar on a traded date now fails the sweep with the engine's message. The registered demo trades and benchmarks SPY only and is unaffected

## D040 Sweeps across a restart, a killed server and the Host header
- Date: 2026-11-10
- A sweep still waiting when the server stops or is killed stays queued. The next start checks its stored request again and runs it under the same id; a request the cache no longer supports fails with the reason. The sweep that was running is marked failed and is not rerun, so a sweep that brings the server down cannot do so again on every start. This replaces the earlier rule that every unfinished sweep is marked failed (D017, D018)
- Each pool worker waits on the process that started the pool (`multiprocessing.parent_process()`) in a daemon thread and exits when it is gone. A killed server cannot terminate its workers; under forkserver on Linux they, the fork server and the resource tracker kept running afterwards
- Requests whose Host header names anything other than 127.0.0.1 or localhost get 400 (Starlette's `TrustedHostMiddleware`). The API has no authentication (D016), and a page on another site can resolve its own name to 127.0.0.1 and call the API from the visitor's browser; such a request carries that site's name as its Host
- The test that kills the server lists processes with `ps` and is skipped on Windows

## D041 Two estimates of the independent trials and a floor of ten
- Date: 2026-11-10
- A report estimates the independent trials twice: from the average correlation (Bailey and López de Prado, 2014, Appendix A.3) and from the eigenvalues of the correlation matrix (Nyholt, 2004; METHODS.md Section 5). DSR and MinBTL use the larger estimate, which gives the higher threshold. The report states the trials run and both estimates
- When the smaller estimate is below 10, a PBO or DSR that would be green or yellow gets the verdict `not_assessable` instead, and counts as yellow in the overall verdict, so it cannot be green. One that is red stays red and counts as usual. With few independent trials both checks are lenient: the DSR threshold is hardly raised, and a search with no skill still has an expected PBO near 0.5. Passing then says little, and failing says as much as ever. A grid of four settings used to pass both: with barely more than one independent trial the DSR threshold is near zero and DSR is close to PSR(0), and the PBO ranks take only four values. Ten follows the PBO paper's remark that sensitivity to PBO below 1/10 needs N well above 10
- Withholding the red verdicts too was tried first and dropped: of 360 small synthetic searches, 97 whose only red check was PBO became yellow overall, 30 of them with the other six checks green
- For the floor both estimates count only the trials whose returns vary: a setting that never trades adds no independent trial. The floor catches a grid whose settings all resemble one another. It does not catch a grid made of a few groups of near-copies: both estimates are linear in a mean correlation, and two unrelated groups of 15 copies give about 16
- Reports built under this rule have `schema_version` 1.1. `n_effective` is the estimate used, with `n_effective_correlation` and `n_effective_eigenvalue` beside it; in 1.0 it is the average-correlation estimate, the only one then
- The rule was adopted after the registered results were seen. The reports in `results/demo` are 1.0, are not rewritten (D032) and keep their registered verdicts. `results/posthoc/effective_trials.json` holds a rerun of the three searches on prices fetched on 2026-11-10: the eigenvalue estimates are 72.6, 20.2 and 99.7 against 47.9, 14.0 and 100.0, the deflated Sharpe ratios with the larger estimate are 0.919, 0.979 and 0.147 against the registered 0.945, 0.988 and 0.147, and every DSR and MinBTL verdict is the same. The smaller estimates are 47.9, 14.0 and 99.7, so the floor does not apply. A test checks this against the registered reports
- Not changed: a sensitivity check without neighbours stays yellow (D028)

## D042 Summaries do not round across a verdict threshold
- Date: 2026-11-13
- A percentage in a check's summary is a whole number, or has one decimal when the whole number would land on or cross a line its verdict uses, or read 0% or 100% for a probability strictly between 0 and 1. A value too close to a line for one decimal reads "just under" or "just over" it. A stated figure is therefore on the same side of every line as the value, and on a line only when the value is
- Lines: PBO 0.10 and 0.30, DSR and PSR(0) 0.5 and 0.95, each with 0 and 1; walk-forward efficiency 0 and 0.5; sensitivity retention 0.5 and 0.75 (D022)
- The same holds for the other figures a verdict compares with a line. Sharpe ratios are stated against 0 at two decimals, so an out-of-sample Sharpe ratio of 0.004 reads 0.004, not 0.00. The minimum backtest length is stated at one decimal on the same side of the stated sample length as it is of the sample
- Rationale: whole-number rounding stated a yellow DSR of 0.945 as 95%, its green line, and a PSR of 0.999997 as 100%. The floor message of D041 already avoids rounding onto its threshold
- The registered reports keep their sentences (D032): the moving-average DSR reads 95% for 0.945, both real strategies' PSR read 100%, and the random-signal PBO reads 30% for 0.299, which a new report states as 29.9%. No verdict depends on these sentences

## D043 Registered: tests against buy and hold on samples the grids never saw
- Date: 2026-11-14
- Fixed before any strategy was run on these samples; formulas in METHODS.md Section 8
- Question: after correcting for the search over each registered grid, does any moving-average or momentum setting of D021 beat buy and hold in Sharpe ratio or in mean return (ii) on the US market from 1926 to 1993, and (iii) on each of the other eight ETFs of D009? (i), SPY over D021's sample, was tested after D021's results were known; it is rerun with this entry's code, written to `results/posthoc/` as D029 asks, and shown beside them as post hoc. (ii) and (iii) get separate answers, each with a familywise error rate of 0.05; no test combines them, and the chance that either holds a false finding is at most about 0.10
- Terms: a sample is one instrument over its dates, so (ii) is one sample and (iii) eight. A family is one sample, one grid and one criterion, with all the grid's settings tested together: 4 families in (ii) and 32 in (iii)
- Grids: D021's, unchanged. Moving-average crossover: fast 5 to 50 and slow 60 to 250 days, long only or long/short, 128 settings. Time-series momentum: lookback 42 to 378 days in steps of 21, long only or long/short, 34 settings. `ticker` is each sample's instrument, and windows count rows. A grid's aligned days start once all its settings have a signal (D023), 250 rows into a sample for the moving average and 379 for momentum, so the two grids of a sample use different days
- Samples:
  - (ii) The value-weighted US market from the daily Fama/French 3 factors file of the Kenneth R. French Data Library: its 17,863 rows from the first, 1926-07-01, to 1993-01-28, the last before SPY's first bar in D021, so no day overlaps D021's sample. The file used was downloaded on 2026-11-14 with Last-Modified 2026-10-27; it was built from the 202609 CRSP database, ends on 2026-09-30 and has SHA-256 96c23b88e651cbfff3740a53f8225e59ee39893371e96385a1d8125ec2cd9c89. Its 17,863 data lines as published have SHA-256 a7e075c925bf89d9e13273307390848530e237a63bacf67086d4a54770adcb85, which later months do not change. Aligned days: 1927-05-03 to 1993-01-28, 17,613 days, for the moving average; 1927-10-05 to 1993-01-28, 17,484 days, for momentum. The file has 1,158 Saturday rows, from 1926-07-10 to 1952-05-24, when the exchange traded on Saturdays; in those years a year has about 280 to 300 rows, and a 200-row window spans about eight months instead of nine and a half
  - (iii) QQQ, IWM, EFA, EEM, TLT, IEF, SHY and GLD from the project's Yahoo fetch (D006) between 2026-11-14 12:39:45 and 12:40:42 UTC, each from its first bar to 2026-10-30, D021's last day; D011's checks reported no error. The rows used, their aligned days for the moving average and for momentum, and the SHA-256 of their dates, opens, closes and adjusted closes as the runner writes them (`relative.prices_sha256`):
    - QQQ: 1999-03-10, 6,955 rows; from 2000-03-06, 6,705 days; from 2000-09-07, 6,576 days; e33961c8b29f960a3860cf4ea381f2b09645a17de0224208233d5c8f7ba6f9f2
    - IWM: 2000-05-26, 6,647 rows; from 2001-05-24, 6,397; from 2001-12-03, 6,268; 9a4b5cb6549e7cfe339a06a3a7274c7dfbe02e9070f6c2378623e2dfa29331f2
    - EFA: 2001-08-27, 6,332 rows; from 2002-08-29, 6,082; from 2003-03-06, 5,953; 3e841f8a8b20410d6dc79c725584848f852878bc61932b4c5d48f6691d8e9f9f
    - EEM: 2003-04-14, 5,926 rows; from 2004-04-12, 5,676; from 2004-10-14, 5,547; 610e52b1bb5ab439e26fd6be63c05b74451f7d5b894f8b8de188af233aa56710
    - TLT: 2002-07-30, 6,104 rows; from 2003-07-28, 5,854; from 2004-01-30, 5,725; f76bebe14fd0a1e762a4404733ed260bff9585ed66aa809cfdec09ed0d3897b3
    - IEF: 2002-07-30, 6,104 rows; same days as TLT; 32c1d0c98c0ac8c6e35e1883edd39942e4e70feac1d16f1ebcdd2085cee89dee
    - SHY: 2002-07-30, 6,104 rows; same days as TLT; 41f7c3e229c2bfe0725ec7a6cc83b641f74033ace60aefc276f804813472f2d7
    - GLD: 2004-11-18, 5,522 rows; from 2005-11-15, 5,272; from 2006-05-23, 5,143; aaebb8c231763326eccf90b9e47535060bd467a36d4172b986c2259ebf77b9a7
  - They share their dates with (i), and QQQ and IWM are US equity funds, so (iii) is new instruments over a known period, not independent of (i)
  - (i) SPY from 1993-01-29 to 2026-10-30, as in D021, from the same fetch: 8,497 rows; aligned days from 1994-01-25 (8,247) and from 1994-08-01 (8,118), as in D021's reports
- Returns: in (ii) `Mkt-RF` and `RF` are percent per day; their sum divided by 100 is the market's daily total return, dividends included. (iii) and (i) use Yahoo's adjusted closes, which include dividends, and opens adjusted by the same day's factor (D006, D013)
- Fills: in (ii), which has no opens, a target decided at close t is traded at close t+1 and earns the moves after it (D044), one session later than D013's open of t+1. In (iii) and (i) it is traded at that open, so it also earns the move from the open to the close
- Costs, per unit of value traded (D014): entering from cash pays once and a switch from long to short twice; positions are not closed at the end. (i) and (iii) pay D014's 6 bps per side. (ii) pays 84 bps per side, the average one-way cost of trading NYSE stocks over 1925 to 2000 in Jones (2002, Section 2.3), half the quoted spread on Dow Jones stocks plus the average one-way commission. His text puts that cost below 0.50% in 1926 to 1928 and from 1991, and at 1.00% or more from 1953 to 1975; his one-way commissions were 0.27% in 1925, 0.67% in 1932, 0.88% in 1964 and 1965 and 0.90% in 1974. He gives no average for 1926 to 1993 alone, and a constant is a simplification
- Cash: r_f = 0 and uninvested capital earns nothing (D015), so Sharpe ratios are on nominal returns, as in Romano and Wolf (2005, Example 2.2). This works against settings that are often out of the market
- Benchmark: buy and hold of the same instrument through the engine with the same fills and costs (`report.buy_and_hold`). It enters before the aligned days and pays no cost on them
- Criteria, for setting k with net daily returns x_k on its grid's aligned days and the benchmark's b: the Sharpe difference SR(x_k) - SR(b), daily Sharpe ratios with standard deviations over T - 1; and the mean difference mean(x_k - b)
- Tests, on one stationary bootstrap (Politis and Romano, 1994) that resamples whole days for every setting and the benchmark together: White's (2000) Reality Check; Hansen's (2005) SPA, studentized with the variance implied by the stationary bootstrap, with lower, consistent and upper p-values; Romano and Wolf's (2005) studentized StepM. White's theory covers smooth functions of means such as the Sharpe ratio; the studentization of the SPA and StepM for the Sharpe difference uses the delta method, an adaptation
- Deciding run: mean block length 10 days (q = 0.1, the value of Sullivan, Timmermann and White, 1999), B = 10,000 resamples, `default_rng(0)` for every family, the decision costs, cash earning nothing, and every aligned day
- Decision: a family's p-value is its SPA consistent p-value in the deciding run. Holm (1979) adjusts the p-values within (ii), m = 4, and within (iii), m = 32. A finding is a family whose adjusted p-value is at most 0.05
- StepM runs in every family at 0.05/m, 0.0125 in (ii) and 0.0016 in (iii), so the chance of naming any setting wrongly within (ii), or within (iii), is at most 0.05. A setting it names lies in a finding: a rejection at 0.05/m implies that the family's upper, and so its consistent, SPA p-value is at most 0.05/m
- Sentences, filled in and otherwise unchanged:
  - a finding with settings named: "On <sample>, <grid> settings beat buy and hold in <criterion> after correcting for the grid and for the <m> families of the question (Holm-adjusted p <p>). The settings shown to do so are <settings>."
  - a finding without: the same first sentence, then "No single setting is shown to."
  - no finding in a question: "On <(ii) or the eight ETFs>, no setting of either grid is shown to beat buy and hold in Sharpe ratio or in mean return after correcting for the grids and for the <m> families (smallest Holm-adjusted p <p>)." Never "no setting beats buy and hold"
  - These sentences come first in any report of the results. The reported variants follow in fixed tables; a comment on them is marked as interpretation and does not qualify the sentences
- Reported, deciding nothing, at mean block length 10 unless stated: the Reality Check and the lower and upper SPA p-values; the deciding run at mean block lengths 5, 20 and 50; (ii) at 0, 6, 25 and 50 bps; (ii) with uninvested capital earning `RF`, short proceeds still earning nothing, and Sharpe ratios on returns in excess of `RF`; (ii) split at 1960-01-04, its first row of 1960, into two parts of the same aligned days, 4 families each, with signals that carry across the split; and the settings D021 selected on SPY (fast 10, slow 200, long only; lookback 273, long only) against buy and hold on each sample, one setting each, by the SPA consistent p-value, which for one setting is a one-sided studentized bootstrap test, under both criteria
- Rough critical difference, for orientation only: for a long-only setting whose daily returns correlate about 0.8 with buy and hold, with independent returns and annualized by √252, the standard error of the annualized Sharpe difference is about 0.08 over (ii) and 0.12 to 0.14 over the ETFs. Counting the grid and Holm's first step, a finding needs about 0.25 to 0.28 on (ii) and 0.45 to 0.55 on the ETFs, so smaller true differences are unlikely to be found. Long/short settings correlate about 0.4 to 0.5 with buy and hold, and their standard errors are about 1.5 times larger. Before 1952, with about 280 to 300 rows a year, √252 understates annualized figures by up to about 9%; annualized figures decide nothing
- Fixed before the run: the code is that of the commit pushed after this entry, run only once its tests pass in CI, and the results record the commit. The data are the files identified above, left untouched until the run; if one is lost or its digest differs, the run stops and is reported, and nothing is fetched again without a new entry. Data are used as the pipeline gives them: D011's checks must report no error, and nothing else is cleaned. An error in code or data found after the run is reported in a new dated entry, with corrected figures beside the registered ones, which stay the decision
- Known before this entry: D021's results, and post hoc checks on (i) made with other code that is not in the repository: the Reality Check, an SPA and StepM over both grids against buy and hold, and tests of the two selected settings alone with heteroskedasticity and autocorrelation consistent standard errors. None showed a setting beating buy and hold. (i) is rerun with this entry's code after this entry, as post hoc. The choice of the SPA consistent p-value to decide, and of 10 days, was made knowing those checks. Sullivan, Timmermann and White (1999, Tables III and V), on the DJIA price index with 7,846 rules, without costs, against the benchmark of being out of the market (the risk-free rate for the Sharpe ratio), not buy and hold: Reality Check p 0.000 for the best rule in every subperiod from 1897 to 1986, except 0.056 on the Sharpe ratio over 1915 to 1938; over 1987 to 1996, 0.341 on mean return and 0.903 on the Sharpe ratio; on S&P 500 futures over 1984 to 1996, 0.908 and 0.987. Their subperiods 1915 to 1938, 1939 to 1962, 1962 to 1986 and 1987 to 1996, and the futures sample, overlap (ii). Bajgrowicz and Scaillet (2012), with a false discovery rate and the same benchmark of being out of the market: no outperformance from 1962 to 2011 even without costs, and one-way costs of 16, 35 or 70 bps remove the outperformance of 1897 to 1962. Hsu and Kuan (2005), against no position, without costs: S&P 500 over 1990 to 2000, Reality Check p 0.22 and SPA consistent p 0.21 on mean return. None of the three tests against buy and hold. The grids hold conventional values, such as a 200-day average and a 12-month lookback, whose popularity owes something to long US histories that include 1926 to 1993, so (ii) is unseen by these grids but not by the practice that chose such values. Of the French file only its dates and number of rows were read before this entry, and a digest of its lines taken. The eight ETFs' prices were fetched and checked for quality: D011 looked at the 105 days of the whole universe with a robust z-score above 10, all real market events, and D038 counted stale opens. The repository holds no strategy or buy-and-hold result on them
- Sources outside METHODS.md: Jones, C. M. (2002), A century of stock market liquidity and trading costs, working paper, Columbia Business School, version of 2002-05-22; Bajgrowicz, P., and Scaillet, O. (2012), Technical trading revisited: False discoveries, persistence tests, and transaction costs, Journal of Financial Economics, 106(3), 473-491; Hsu, P.-H., and Kuan, C.-M. (2005), Reexamining the profitability of technical analysis with data snooping checks, Journal of Financial Econometrics, 3(4), 606-628
- Data: the French zip is downloaded over HTTPS into `data/raw/`, not committed (D003). The library shows a copyright line and no other terms; only statistics are committed
- Results: `results/relative/french.json` and `etfs.json`, and (i) in `results/posthoc/relative_spy.json`, each directory checked by CI against its `SHA256SUMS` (D032). The report format does not change: these tests are not checks of a credibility report, and buy and hold stays outside its verdicts (D021)
- Update (2026-11-14): D046, made before the run, corrects the SPA p-value when no setting's statistic is positive, states how the cash variant and the StepM level of (iii) are read, and corrects two test descriptions in METHODS.md Section 8

## D044 A market known only by its returns fills at the next close
- Date: 2026-11-14
- `Prices.from_returns` builds a market from close-to-close total returns, the only prices the Fama/French files give (D043): the close is wealth compounded from 1, and each day's open is set to that day's close. The engine is unchanged, so a target decided at close t is traded at the open of t + 1, which is close t + 1, pays its costs there and earns the moves after it. That is one day later than D013's next open and the earliest fill such data allow without trading at the close that formed the signal
- Opens equal to the same day's close come from this construction; they are not the stale opens of D038, whose check runs on fetched prices only
- Rationale: one construction keeps the engine's costs, drift, ruin rule and look-ahead tests for both kinds of market. D013's remark that a next-close fill adds delay for no realism holds for data with opens
- Update (2026-11-14): "one day later than D013's next open" should read "one session later than D013's next open": the fill is at the close of t + 1, where D013 fills at the open of t + 1. It remains the earliest fill such data allow without trading at the close that formed the signal

## D045 arch for cross-checks of the data-snooping tests
- Date: 2026-11-14
- arch 9.0.0 (NCSA licence), uploaded to PyPI on 2026-11-11, is a development dependency locked by hash in `uv.lock` and used only by the tests of METHODS.md Section 8. It brings statsmodels, and scipy, which empyrical-reloaded already needs; the runtime still has no scipy (D026)
- The tests compare with it where its definitions match the papers: the Reality Check without studentization, the three SPA p-values within bootstrap error, and the settings StepM rejects on a clear case. Its differences are stated there: arch studentizes inside every resample (Götze and Künsch, 1996), which Hansen's SPA does not; its `RealityCheck` studentizes by default, so the Reality Check is compared with `SPA(studentize=False)`; its StepM recentres with the consistent rule at every step, where Romano and Wolf recentre every setting; and its statistic leaves out Hansen's floor at 0, which changes nothing when some setting's statistic is positive
- Rationale: an independent implementation of the same tests, maintained, with wheels for Python 3.14
- Update (2026-11-14): only for the Reality Check without studentization do arch's definitions match the papers; the test compares it within four bootstrap standard errors. The three SPA p-values agree within 0.02, which covers a bootstrap error of about 0.005 and arch's studentization inside each resample, and StepM is compared on the settings it rejects in a clear case. Of the four differences above, the test and METHODS.md Section 8 state only the first

## D046 Corrections to D043 and METHODS.md Section 8 before the run
- Date: 2026-11-14
- Made before D043's study was run, when none of its results existed. D043 and Section 8 stay as written, apart from a dated pointer to this entry in each; where they differ from this entry, this entry holds. The run uses the code of the commit pushed after this entry, once its tests pass in CI
- SPA p-value: Section 8 counts the resamples with T^SPA*_j > T^SPA, and both are floored at 0. When no setting's t_k is positive, T^SPA = 0 and the count is the share of resamples in which some recentred setting comes out positive. For the lower and consistent p-values, which keep a setting clearly below the benchmark at its own mean, that share falls towards 0 as the settings fall further below, so the more clearly a family's settings trail buy and hold, the more likely it is to be a finding. The p-value counts T^SPA*_j >= T^SPA instead. It is 1 when T^SPA = 0: a test that rejects when T^SPA exceeds a bootstrap critical value, which is at least 0, cannot reject at 0. When T^SPA > 0 it differs only for a resample whose statistic equals T^SPA exactly. This holds for the lower, consistent and upper p-values, in every family and in the tests of D021's selected settings, which so become the one-sided tests D043 calls them
- D043's statement that a StepM rejection at 0.05/m implies an upper SPA p-value of at most 0.05/m still holds whenever StepM's first critical value is at least 0, that is, whenever more than a share 0.05/m of its resampled maxima are at least 0; each recentred setting alone is at least 0 in about half of the resamples
- Cash variant of (ii): "uninvested capital" is the capital not held in a position. Every position the grids take holds all of it, long or short, at a weight of 1 or -1 that D013's daily rebalancing restores, so the rate is earned only on a day with no position from the previous close: the day at whose close a position is entered earns it, and the day at whose close a position is closed does not. The proceeds of a short earn nothing. In Section 8's description of the test of this rule, "entry and exit days included" should read "the entry day included and the exit day not"
- StepM level of (iii): D043's "0.0016" is 0.05/32 = 0.0015625 rounded. The level is 0.05/m as D043 defines it; the bound of 0.05 in the same sentence needs it (32 × 0.0016 = 0.0512)
- Section 8, the test against arch: StepM is compared on 15 settings, three of them with 0.0015 a day added, over 2,000 days, with B = 5,000; the 20,000 resamples and the single setting with 0.0004 a day added are those of the Reality Check and SPA comparisons
- Nothing else in D043 or Section 8 changes

## D047 One server per data directory, enforced by a lock
- Date: 2026-12-16
- A second server started on a data directory in use marked the first server's running sweep failed and ran its waiting sweeps a second time, because start-up recovery treats every running sweep as left by a stopped server (D018, D040)
- The server now holds an exclusive lock on `server.lock` in the data directory from before start-up recovery until it stops, so a second server on the same directory exits at start with an error that names the directory and leaves the first server's sweeps untouched
- The lock comes from the standard library (`msvcrt.locking` on Windows, `fcntl.flock` elsewhere), and the operating system releases it when the process ends, so a restart after a crash or a kill starts normally

## D048 A sweep's report counts earlier sweeps on the same data
- Date: 2026-12-18
- A sweep's report counted only its own trials, so a user who reran grids on the same ticker and dates got a deflated Sharpe ratio and a PBO computed as if each sweep were the first, although METHODS.md Section 5 counts every trial run on the data
- A report now also counts the stored trials of each earlier finished sweep that traded one of its tickers, taken oldest first, when they share at least `Settings.min_days` dates with the sweep's own trials and those already counted; deleted results are not counted, and the summaries name them (D055). A shorter overlap is not counted because it would leave the checks fewer days than a report needs. Trials are counted by configuration (strategy, parameters with their defaults, costs and cash rate), so a configuration run again on other dates, with another benchmark or inside a larger grid counts once when its returns are bit-identical on the dates they share (D055); other costs or another cash rate (D052) give other returns, so they make another configuration
- The counted trials enter N, the variance of the Sharpe ratios, both estimates of the independent trials and PBO on the dates they all share; the selected trial keeps its own sample, and the DSR and PBO summaries name each counted sweep with its trials and those dates. Since N has no cap, CSCV evaluates its 12,870 combinations 64 at a time, which takes about 0.13 MB per trial at T = 8,000 (D017), and reports keep `schema_version` 1.1 because METHODS.md already defined their fields over every trial run on the data

## D049 Strategies outside the registry
- Date: 2026-12-18
- Searches and walk-forward analysis looked strategies up by name in the registry, so a user could test only the five built-in strategies
- `run_grid` now also takes a strategy class written like the registered ones: a frozen dataclass whose fields are the parameters, with `warmup` and `weights`. Walk-forward analysis builds the class from the trials, and `trials.json` and the report record its class name. Registered names work as before
- Worker processes import the class from its module; a class they cannot load, such as one defined in a notebook, runs in the calling process (D053)

## D050 Prices from a CSV file
- Date: 2026-12-18
- Prices came only from yfinance, so a user could not test a strategy on prices of their own
- `data.update --csv FILE` stores each file's bars under the ticker its file name gives (`XYZ.csv` is XYZ) in place of fetching, and runs the price checks of D011 on the imported files together, so their stale and gap checks compare them with each other. A file has a header row naming the columns date, open, high, low, close and optionally volume, in any order, then one row per trading day, oldest first, with the date as YYYY-MM-DD and a number in every other field. Prices are used as given, so they should already be adjusted for splits and dividends; the adjusted close is the close
- A file that breaks the format is refused with a message that names the file, the row and what was expected, and no file of the import is stored
- Update (2026-12-20): a file that fails a check of D011 was stored all the same, so a price of 0 or a header without rows reached `data/`, and a value of nan or inf passed the format, which refuses an empty field. The import now checks every file before it stores any and stores none if any file has an error or cannot be read or written, renaming the files into place only once all are written, naming the missing file where it printed a traceback; nan and inf are refused as an empty field is. A file that ends before the others is a warning in an import, since its range is the user's own, such as a delisted stock's, and stays an error for fetched prices. It prints each warning with the errors, with its check, ticker and date, so the jump of a split the prices ignore is seen where only the count of warnings was printed
- Update (2026-12-20): an import took its trading days from its own files alone, so a single file missing 1 to 21 trading days was stored without a warning. The dates of the prices already stored are now trading days too, by the rule of D011, and with none stored, so are the weekdays in a run of three or more without a file's bar, as trading days of that file alone, since such a run can hold holidays on which the other files have no bar either; two in a row are not flagged, since markets have closed for two weekdays, as for Hurricane Sandy in 2012. Each such day without a bar is a gap warning, and the file is still stored. So a first import into an empty `data/` of a file that covers 2001 warns on 11 to 14 September, when the market was closed
- Update (2026-12-20): a file named for a ticker of the universe (D009) was stored without a word, and the next `data.update` replaced its prices with Yahoo's: after an import of `SPY.csv`, the update fetched SPY's full history and the close of 2000-01-03 went from 90.61 to 145.44. Such a file now gives one warning, with the check `universe`, that `data.update` replaces its prices with Yahoo's, and it is still stored
- Update (2026-12-22): the files yfinance writes were refused for their capitals, their dates with a time and a zone, and their extra columns, and the message led a user to delete `Adj Close`, which turned SPY's growth from 2005 to December 2026 from 9.06 times into 6.08. Names are now read without regard to case and with `_` as a space, a time and a zone after the date are cut off, and `Dividends`, `Stock Splits` and `Capital Gains` are ignored, since yfinance's prices already allow for them. With an `Adj Close`, the open, high and low are adjusted by its ratio to the close, as fetched prices are (D013), and the close is the adjusted one; only the adjusted prices are stored, since the adjustment check of D011 needs the dividends such files often lack. Any other column is still refused, as is `yf.download`'s header over two rows, whose message says how to write one row. The four files yfinance 1.8.0 writes for SPY with one row of names, by `Ticker.history` and by `yf.download(multi_level_index=False)`, each adjusted and not, import with the same growth
- Update (2026-12-22): a time other than 00:00 after the date is refused, since a bar at midnight in Tokyo written in UTC carries the date of the day before. Without an `Adj Close`, a file with a `Stock Splits` column whose close moves on the day of a split by about its ratio, nearer to it than to no move, is refused as well, since its prices are not adjusted; a split by less than 5 for 4 can pass for a day's move and is not judged. On eight stocks from Yahoo with 55 splits, the files of `Ticker.history` import and the same prices as traded are refused

## D051 Interest on cash
- Date: 2026-12-18
- The engine credited capital outside positions with nothing (D015), although the relative study already had a variant in which it earns the risk-free rate (D046)
- `Prices.cash_rate` is a daily rate, 0 by default, or one rate per price date (D052). The capital outside positions at a close, 1 minus the gross exposure of the drifted weights, earns it in the next day's overnight leg (D013), so a day that enters a position at its open earns the rate and a day that closes one does not, as in D046
- A short holds its capital as margin, so neither that capital nor the short's proceeds earn the rate, and it pays the borrow fee of D056; above a gross exposure of 1 the shortfall pays the rate
- With the default of 0 every return is unchanged bit for bit, so the registered results stay as committed (D032)

## D052 Cash at the 3-month Treasury rate of each day
- Date: 2026-12-18
- One daily cash rate for every day (D051) cannot show what cash earned when it was held: the 3-month Treasury yield averaged under 0.2% a year from 2009 to 2015 and in 2021, and 4.5% in 2007 and 5.3% in 2023
- `Prices.cash_rate` also takes one rate per price date, and `MarketData.with_cash_rate` and the API's `cash_rate` take a daily rate of at most 0.001 in size, which keeps out yearly and percent figures, or "DGS3MO". With DGS3MO the night after each close earns the newest yield published by that close (D010), in percent a year, divided by 100 and by 252 trading days; over holidays and missing values the newest yield carries forward, and a price date with no yield observed in the 7 days before it, the age at which D011 calls a daily series stale, is refused with its date
- `trials.json` and the report record the rate, the number or the series id, so a result can be reproduced from its saved files, and a sweep's configuration (D048) includes it, so sweeps that differ only in the rate count as separate trials. Reports have `schema_version` 1.2; files written before record no rate and read as 0, and a report refuses data whose rate differs from its trials', so the benchmark and walk-forward analysis earn the rate the trials did

## D053 A strategy the worker processes cannot load runs in the calling process
- Date: 2026-12-18
- A strategy class defined in a notebook or with `python -c` belongs to a `__main__` that worker processes started by forkserver or spawn cannot import, so `run_grid` stopped with BrokenProcessPool unless the caller passed `processes=1` (D049)
- Before handing out trials, `run_grid` pickles the class by reference and has each worker load it; when that fails, it runs the trials in the calling process and warns in one line that it does. The workers decide because the class also pickles in the calling process when they cannot find it, and a test of `__main__` would be wrong under fork and for a class a script defines under `if __name__ == "__main__"`
- The trials are the same as with `processes=1`, and registered names skip the check, so sweeps and the registered studies run as before

## D054 Python 3.12 and later
- Date: 2026-12-18
- The package required Python 3.14 (D005), so a team on 3.12 or 3.13 could not install it
- `requires-python` is `>=3.12`. Code that only 3.13 or 3.14 runs is replaced: annotations that name their own class are quoted, two caught exception types are parenthesized, and `run_grid` calls `os.process_cpu_count()` and `ProcessPoolExecutor.terminate_workers()` where they exist and takes the same steps where they do not. Where 3.12 and 3.13 would fork its workers, as on Linux, `run_grid` starts them with forkserver, the default from 3.14, since fork can deadlock a process with threads such as the API server's. This includes a fork the caller chose, since 3.12 sets the start method to fork whenever it starts forkserver or spawn workers, so the two cannot be told apart
- PSR and DSR compute the normal CDF as 0.5 erfc(-z/√2), as `NormalDist.cdf` does from 3.14, so on one platform they have the same digits on every supported version; the 0.5 (1 + erf) of 3.12 and 3.13 differs in the last digits and is 0 below a z of about -8.4
- mypy checks against 3.12, so a call that 3.12 lacks fails the type check, and CI runs the lint, the tests and the notebook check on 3.12, 3.13 and 3.14

## D055 Grids run with `run_grid` count each other through a ledger
- Date: 2026-12-18
- Only the API counted earlier sweeps (D048), so a user who ran grids with `run_grid` got N for one grid, and a report on the best of ten grids overstated its deflated Sharpe ratio without saying so; deleting stored results also made N smaller without a message
- `run_grid(..., ledger=Ledger(path))` records each grid's trials in a directory the user names, and a report on trials recorded there counts every other sweep it holds, later ones included, by the rule on dates of D048; `Ledger.load` reloads a sweep without counting it twice. One ledger is one study and has no ticker filter, so grids of another study in it only make N larger. Two trials are one when the strategy is the same (a registered one by its registry name, given by name or by class, any other class by its qualified name), the parameters are the same with the class's defaults filled in, and the returns are bit-identical on the dates they share; any other trial is new. So a strategy whose code, constants or helpers changed its returns counts again, and a rerun counts once, without reading any source. The API counts by the same rule. A sweep's id is claimed by creating its directory, so two processes never share one, and the index is read before a grid runs, so a damaged line fails at once with the file and line number
- The PBO and DSR summaries always say what N covers: this sweep alone when no ledger was given, or each other sweep counted with its trials. They also name each other sweep that shares too few days, with those days, and each sweep whose results were deleted and whose dates overlap enough to have counted, as leaving out up to its trials not otherwise counted. For this each ledger line records the sweep's configuration and first and last dates, and an API sweep keeps its row, whose request bounds its dates (D018). Deleting the ledger, or `data/jobs/`, starts the count again; the report endpoint answers 404 for a sweep whose results were deleted
- Nothing records trials unless a ledger is given, so the registered studies run as before. Their committed results and every number in them are unchanged; a rerun's PBO and DSR summaries add one sentence saying that no ledger was given
- Update (2026-12-22): saved trials hold the strategy's name alone, so a report on a sweep that `Ledger.load` reloaded stopped with "unknown strategy" for any class outside the registry, whose class walk-forward analysis needs. `Trials.load` and `Ledger.load` now take the class and refuse one whose name is not the stored one, naming both; without it the returns still load, and the error says to pass the class. The report is then the one the run itself gives. The name is the class's without its module, so a class of a file run as a script and the same class imported are one, and a class edited since the run, or another of the same name, is not told apart

## D056 Shorts pay a borrow fee
- Date: 2026-12-18
- A short paid nothing to borrow its shares (D015, D051), so every strategy that shorts looked better than it would at a broker. Across a large lender's loans from April 2000 to September 2001, D'Avolio (2002, "The market for borrowing stock", *Journal of Financial Economics* 66, 271-306) finds a value-weighted cost to borrow of 25 bps a year (p. 273; Table 3: 0.17% for the 91% of stocks on loan at general collateral, 4.30% for the specials), and S&P 500 constituents are almost always general collateral. Of the engines a user may compare with, LEAN (2f0b9b5) has `ShortMarginInterestRateModel`, which charges a fee rate on the holding's market value over 360 for each calendar day, but its default brokerage model returns the null model; zipline-reloaded (bdf356f) charges no borrow fee, its ledger only making a short pay dividends (`ledger.py:217`); NautilusTrader's documentation (d01dfc1) shows none for equities
- `Costs.borrow_bps`, 25 by default, is a yearly rate on the value of a short: one number for every ticker, or a rate per ticker, which must name every ticker the weights short or `run` refuses before it runs and names the ticker. The shorts held at a close pay a 252nd of their rate on their value at that close in the next day's overnight leg, where cash earns its rate (D051, D052), so the day a short is entered pays nothing and the night before it is closed is paid; LEAN's calendar days over 360 come to 1.4% more a year. `Result.borrow` is each night's fee as a fraction of the previous close's value, and a backtest through the API reports `annual_borrow`
- `trials.json`, ledger lines, stored sweep requests and reports record the rate, and reports have `schema_version` 1.3. Anything written before records none and reads as 0, and another rate is another configuration (D048, D055), even where long-only returns are unchanged: a run without shorts gives the same bits at any rate
- The registered studies set the rate to 0, since D021 and D043 predate it, so a rerun keeps their registered configuration; their committed results are unchanged

## D057 Limit and stop orders
- Date: 2026-12-19
- Every target filled at the next open (D013), so a strategy could not buy a dip or sell on a stop, which comparable engines offer (backtesting.py ca2e261, `Strategy.buy(limit=, stop=)`, `backtesting.py:219-240`)
- A strategy may now have `orders(data) -> Orders`, a limit and a stop price for the target of each close. The order acts on the next bar only and expires there unfilled; it is a buy if the target is above the weight at that close. It fills at the open when the open meets either price, else at the stop when the bar reaches it, else at the limit, touching included. Trigger and fill prices match backtesting.py (`backtesting.py:887-921`), as does the stop first within a bar (`:810-811`); there, orders live until cancelled (`:435`, `:1049`) and a limit with a stop is a stop-limit order (`:887-914`). Here the pair is a bracket, since a target carries one order and a daily bar does not tell where prices went after a stop
- A filled position trades at the fill price to its target of the open's value after costs and pays fees and slippage on that notional, as a market order does (D014); an unfilled one keeps its shares. A day whose fills, beside a position an unfilled order kept, would take gross exposure above `max_leverage` stops the run with an error naming the date, since the book would hold more than the cap allows. Cash interest and the borrow fee are unchanged (D051, D056). Strategies do not see their fills
- `Prices` has `high` and `low`, which `load_prices` and the API's data carry; a market of returns has none and refuses orders (D044). With orders the engine steps through the days; without them it runs as before, so the registered studies and every run without orders give the same bits

## D058 FRED downloads are retried for minutes
- Date: 2026-12-19
- The data run of 2026-12-19 failed because the fredgraph CSV download answered 403 Forbidden from Akamai: to every try of all five series in its first attempt and to three of five in its rerun, each refusal outlasting the 30 s of retries D012 gives a request. From another address, 34 requests sent a minute apart or back to back as the update sends them, with Python's and curl's default user agents and one naming the project, were served 18 times; refusals did not follow the user agent and came in runs of up to four minutes, while the site's HTML pages answered
- A FRED download now retries after 15, 30, 60 and 120 s, so its five tries span about four minutes, and its requests name the project in their user agent. With refusals as quick as those seen, about 10 s, a run that FRED refuses throughout takes about 23 minutes, within the workflow's 30

## D059 The 3-month Treasury yield from the Treasury, and no retries of a refusal
- Date: 2026-12-19
- The data update failed on every run after D058, each time on DGS3MO after its four minutes of retries. In 10 requests to the fredgraph CSV download on 2026-12-19, each 200 came from Apache with `cache-control: public` and each 403 from Akamai: DGS10, DFF and UNRATE were served every time, DGS3MO and DTB3 refused every time, and DGS10 refused once a query parameter kept the cache from answering. Five more requests at 22:17 UTC refused DGS3MO and UNRATE and served DGS10, DFF and CPIAUCSL from the cache. FRED refuses whatever its cache does not hold, so a retry cannot help
- DGS3MO now comes from the Treasury's daily par yield curve, the "3 Mo" column of one keyless CSV file a year from 1990 on `home.treasury.gov`, which H.15 and FRED copy. On the 9,243 days from 1990-01-02 to 2026-12-17 both have, the two agree to the digit; FRED's 0.00 on 2008-12-10, 12-18 and 12-24 is a blank cell at the Treasury, so the yield before carries forward on those nights. The series keeps its id, its publication on the next Fed business day (D010), its 7-day staleness limit (D011) and its arithmetic (D052); since the file starts in 1990, where FRED's starts in September 1981, a cash rate at DGS3MO is refused before 1990-01-03
- A 403 now fails the download at once, naming the series and the host, and other errors are retried with the 2 to 16 s backoff of D012, which replaces the four minutes of D058

## D060 The 10-year Treasury yield from the Treasury as well
- Date: 2026-12-19
- In the first data run after D059, run 50547537499 on 2026-12-19, the Treasury served DGS3MO while FRED refused DGS10, DFF, CPIAUCSL and UNRATE with 403
- DGS10 now comes from the "10 Yr" column of the same Treasury files, under the same rules as DGS3MO (D059). On the 9,246 days from 1990-01-02 to 2026-12-17 both have, it equals FRED's DGS10 to the digit. FRED's starts in 1962 and the Treasury's in 1990; `RateRotation`, the one user of DGS10, also needs DGS3MO, which starts in 1990, so it loses no day it could trade

## D061 Orders step only through the days they act on
- Date: 2026-12-19
- With orders, the engine stepped through every day in Python (D057), so a 500-setting grid of `AboveAverage` with its entry limit on 34 years of bars took 6.5 to 11 times as long as without orders
- A market day, one whose targets all fill at the open, ends at weights that depend only on its targets and prices, except that a zero weight keeps its sign only through a factor above 0, so after a market day the next one is known without stepping. The engine now computes every day as a market day with numpy, adding over the tickers in the order the step adds them, and steps only through the days on which an order acts or a step would refuse or end, and through each day after those until the weights match the market day's again after a market factor above 0
- A test compares every field's bits with those of stepping through every day, on 400 seeded random markets and one whose zero weight would otherwise change sign. Results are the same bits as before on that grid and on 10,000 random markets with longs, shorts, leverage, late listings, missing opens, highs and lows, cash rates, borrow fees and ruin; the grid with orders takes 1.0 to 2.4 times as long as without

## D062 The daily rates from the Federal Reserve Board's H.15 download
- Date: 2026-12-19
- In the data runs after D059 and D060 from GitHub's runners, 50547537499 and 50547983256, FRED refused DGS10, DFF, CPIAUCSL and UNRATE, then CPIAUCSL and UNRATE, and its API needs a key, which is an account of the owner's. The Treasury's files of D059 and D060 start in 1990
- DGS3MO, DGS10 and DFF now come from the Board's H.15 download, the release FRED republishes under those ids: its package of Treasury constant maturities (RIFLGFCM03_N.B, RIFLGFCY10_N.B) and its daily federal funds rate (RIFSPFF_N.D), which has a value for every calendar day as DFF does. Against ALFRED's vintage of 2026-12-18 they agree to the digit on all 11,323, 16,225 and 26,468 days, from 1981-09-01, 1962-01-02 and 1954-07-01, so a cash rate at DGS3MO is again available from 1981-09-02
- This replaces D059 and D060. Their rules stay: each value is used from the next Fed business day (D010), a daily series is stale after 7 days (D011), the cash rate follows D052, and a 403 fails at once

## D063 The monthly series from the BLS API
- Date: 2026-12-19
- FRED's CPIAUCSL and UNRATE are the BLS series CUSR0000SA0 and LNS14000000. Version 1 of the BLS API serves them without a key, 10 years of up to 25 series a query and about 25 queries a day from one address; the BLS flat files answer 403 to scripts
- The update asks for both series in each query, one query per 10 years from 1947 to the current year, 8 in 2026 and 9 from 2027, so one address can run it twice a day before the API refuses, fewer times if others share the address; when the API answers that the day's queries are used up, it fails at once, saying how many queries the run needs and to run it again the next day. A month the BLS never published, such as October 2025, has no row
- In 2027 and every tenth year after, the last query asks for the current year alone, and until that year's January figures come out the API may answer it with no rows for a series or leave the series out; both count as no rows. An earlier query that leaves a series out fails, naming the series and the years
- The values agree with ALFRED's vintages, CPIAUCSL of 2026-12-10 and UNRATE of 2026-12-04, on all 958 and 946 months as data.bls.gov shows them, and the API's rows for 1947 to 1956 and 1967 to 1976 equal both. Release dates still come from D010's rule and its late releases, so they do not change
- Update (2026-12-20): an earlier query that answered a series with no rows was read as no rows, so the update dropped those 10 years and reported success; in a simulated run whose query of 1957 to 1966 answered so, CPIAUCSL kept 838 of its 958 months. An earlier query that answers a series with no rows now fails as one that leaves it out does, naming the series and the years. A failed query other than the answer that the day's queries are used up was sent five times, each counting against the daily limit, and again for the other series; it is now sent twice at most in a run

## D064 A search checks its first and last settings for look-ahead
- Date: 2026-12-20
- The test that recomputes each close's weights on the data known at that close ran on the registered strategies only, so a strategy of a user's own (D049) could read later prices unseen: on SPY from Yahoo, 1993-01-29 to 2026-12-18, with `days` 42 to 2,100 in steps of 21 (99 settings) at the default costs, README's `AboveAverage` made monthly and spread back over each month with bfill got a green report and a selected Sharpe ratio of 2.15, where README's daily `AboveAverage` over the same grid got a red one and 0.75
- Before any trial runs, `run_grid` now recomputes the grid's first and last settings on the data known at up to 20 closes where the weights or an order price change, spread from the first such close to the last: the prices up to that close and the macro observations available by it (D010). If the last row of the weights, the limit prices or the stop prices differs from that close's row computed from all the data, it stops with an error naming the strategy and its setting, the earliest such close among those it recomputes, and both rows. The match is exact, so a strategy must also give the same results each time it runs on the same data, and one whose numbers depend on how many rows it gets, such as a moving average computed by FFT convolution, is refused. A look-ahead that shows only in settings other than the first and the last, or only at closes the check does not recompute, passes
- The check of the two settings takes 67 to 99 ms for `AboveAverage` on 8,806 daily bars and 180 to 259 ms with an entry limit, at a load average of 35 to 37 on four CPUs, which is 2.6% to 3.8% of a 500-setting grid on four processes. Registered strategies pass it, so every result is unchanged
- Update (2026-12-22): a grid on too few days ran to its end before `build_report` refused it. After the check, `run_grid` now takes the first full row of the weights of the same two settings, which bounds the days all trials share, and warns when those are fewer than `Settings().min_days` (1,512). It is a warning, since trials have uses without a report

## D065 Stop-loss and take-profit from the entry price
- Date: 2026-12-20
- A strategy could not exit at a distance from the price it entered at, since its targets and order prices come from the data alone (D057), where backtesting.py 0.6.6 (`Strategy.buy(sl=, tp=)`, `backtesting.py:219-240`) and vectorbt 1.2.2 (`Portfolio.from_signals(sl_stop=, tp_stop=)`) can
- `Orders` now has `stop_loss` and `take_profit`, frames that give at each close a distance for the positions held on the next day as a fraction of the entry price, the fill before costs of the trade that opened the position from zero or from the other side, which resizing keeps; NaN sets none and a distance of 0 or below is refused. A long exits in full at its entry price times 1 - stop_loss or 1 + take_profit and a short at 1 + stop_loss or 1 - take_profit, at the open when the open is through either and else where the bar reaches one, the stop-loss first, paying fees and slippage on that notional; a position entered at the open is checked from that bar and one filled inside the bar from the next, since that bar's high and low may come from before the fill, and inside a bar the levels come before the target's own limit or stop
- After an exit the ticker stays flat until its target is zero or on the other side: a target of zero re-arms it, so the next nonzero target trades as any target does, a target on the other side trades at once, at the next open or through its order, and a target that changes size but keeps its side stays flat
- `Result.weights` is 0 from the day of an exit, the look-ahead check of D064 and walk-forward stitching cover the distances, and without distances every result has the same bits as before. With distances, the engine steps day by day from a day a level or an order acts, through each flat stretch after an exit and each hold after an entry inside the bar, until positions and entry prices are again those of the market days that run with numpy (D061), so such runs are slower

## D066 An empty row of weights holds the shares
- Date: 2026-12-22
- A row of weights with any NaN was flat (D013), so targets set on month ends and empty between, the natural way to write a monthly rebalance, were held for one day a month without a word. On nine ETFs (SPY and those of D043) from December 2005 to 2026-12-18, a sixth each in the three with the highest trailing 252-day return and against the three with the lowest, set on month ends at the default costs, ended at 0.70 of the capital where holding the shares gives 1.27. bt, backtesting.py and vectorbt all hold between a strategy's trades
- After the first full row, a row that is NaN in every column now holds the shares: nothing trades at the next open, the positions drift with their prices, and the cash beside them earns its rate and pays the borrow fee as on any day (D051, D056). Drift can take gross exposure above `max_leverage`, which bounds the targets. A row with some NaN is still flat, since it does not say what to hold, as are the rows before the first full one, which are the warm-up
- On a held row a limit or stop price is ignored, since it belongs to a target, while a stop-loss or take-profit distance acts as on any row. A held row does not re-arm a ticker that a level sold (D065)
- Tests compare long and short targets on month ends, with interest on cash and a borrow rate for each ticker, with a simulation of shares within 1e-12, on a market with and without orders and on one known only by its returns. Every result without such a row has the same bits as before. The registered runs hold none: no setting of their grids, nor buy and hold, gives one on SPY, the other eight ETFs or the US market from 1926 to 1993
- Walk-forward analysis stitches the targets of the trials it selects (METHODS.md Section 2.2), so a window that starts between two rebalances would have held the positions of the trial before it. A window whose first row is empty and that comes after another trial's now takes over from its own trial's run: at its first open it trades to the weights that run has at the close before, whatever limit or stop the row states, and goes on with that run's entry prices and with the tickers a level keeps flat in it. It then earns its own trial's returns, off by one night's drift, since the weights are set at a close as every target is. With only the weights taken over, a stop-loss would be measured from the switch, or from the entry of the trial before if that held the same side, and a ticker the trial had been stopped out of would be bought again at the next rebalance. These weights alone may exceed `max_leverage`, by the drift of the trial's run; every other row keeps the cap. A window that keeps the trial of the window before trades nothing at its start. The alternative, the trial's last full row, would undo the drift since then: a trial that buys once and holds would be reset to its first weights
- The registered strategies write 0 in a row after the first full one that lacks a signal, such as a day on which a ticker has no price, so their results stay as they were: `RateRotation` would have held through a missing price, or bonds for as long as the bonds outlast SPY's prices, and `TimeSeriesMomentum` through the day whose trailing return starts at a missing price
- Without orders the weights of the held days are computed at once from the shares of the last trade, so 20 tickers rebalanced monthly over 8,500 days take 28 ms where daily targets take 26. With orders the days that hold shares are stepped one by one: 0.2 s without distances and 0.45 to 0.6 s with a stop-loss. Daily targets take 36 ms with a stop-loss that never acts, 106 ms with one of 20%, which ends 40 of 3,850 trades and is the case of 5 times as long, and as long as held shares once it is 10% or less and acts often

## D067 A table of trades
- Date: 2026-12-22
- A result held daily series alone, so a user could not see what was bought and sold, and `weights` hides a position that opens and stops out on one day: the 20/50 average on SPY from 2005-06-01 to 2026-12-18 with a 1% stop-loss makes 53 trades, of which the weights show 51
- `Result.trades` has one row per trade: ticker, direction, the date and price of entry and exit, trading days held, return and profit after costs, and the reason it ended: `signal`, `stop`, `target`, `end of data` or `ruin`. It is computed when first read, in about 4 ms for 4,240 trades of one ticker, from the fills the run records, so a grid does not pay for it
- A trade runs from the fill that opens a position from zero or from the other side to the fill that closes or turns it. A change of size within a position is part of its trade, as in the entry price of D065: daily rebalancing changes sizes on most days, and a row for each would bury the trades a user looks for. The profit counts every resize, and the return is the profit over the value bought, or sold short, to open and to enlarge the position. backtesting.py makes a row of each partial exit instead
- A position held at the last close ends there at that close without an exit's costs, as the equity curve values it; backtesting.py sells it at the last bar's open. A sale the target makes at the open counts as `signal` even when the open is through a level, since the target's trade comes first (D065)
- Entries, exits and prices equal those of backtesting.py 0.6.6 for the 20/50 average, long only at 10 bps a side, with a stop-loss of 5% and of 1%, on a committed synthetic series and on SPY, except the exit of a position still held at the end. In both comparisons the weights start a day later than they could, since backtesting.py first acts on the bar after both averages exist; without that, the first trade differs. Returns differ by at most 1.1 times the rate squared, 1e-6, since the engine charges an entry's fee on the value before the fee
- The profits and the interest on cash add up to the change of the equity curve within 1e-12 of its highest value. After a ruin the curve stops at zero (D015) and the profits do not

## D068 A release starts by hand on GitHub's Actions page too, and its run makes the tag
- Date: 2026-12-22
- A release needed a clone and a push of its tag, where a run by hand needs only a browser, a phone's too. `release.yml` run by hand on main takes the version from CHANGELOG.md's newest section, passing over an empty [Unreleased], checks and builds as for a pushed tag, and makes the tag with the release page in its last step, on the commit it started from, so a run that fails leaves no tag. A pushed tag is released as before
- It stops before the build when that section is [Unreleased] or has no date, when `pyproject.toml` has another version, when the tag or its release exists, when the last CI run of that commit on that branch did not succeed, and when it is started on a tag
- On another branch it checks and builds the same and lists in its summary what a run on main would publish
- A tag made with the workflow's own token starts no other run, so a version is released once
- Limits: GitHub names a run before it reads the repository's files, so the version stands in the name of the job and in the summary, and the run is called `release from main`. GitHub refuses the workflow's token a tag on a commit whose workflow files differ from main's, so a run fails without a tag when a change to them lands on main while it runs

## D069 Releases are on PyPI
- Date: 2026-12-23
- An install named a git address, so it needed git and took the main branch instead of a release
- `release.yml` uploads the wheel and the source archive to PyPI by Trusted Publishing, which stores no token: a job of its own in the environment `pypi` holds the only right to upload. It gets the files the build job checked, and the job after it puts the same files on the release page and makes the tag, so a failed upload leaves neither and the run can be started again. A second run by hand waits for the first, so two commits cannot each upload a part of one version
- PyPI shows README.md by itself, so its links are absolute and lead to main, and a test refuses a relative one
- Limit: an upload is final and the tag comes after it, so a change to a workflow file that lands on main while a release runs (D068) leaves the version on PyPI without a tag or a release page

## D070 The package states version ranges
- Date: 2026-12-23
- Every dependency was pinned to one version, so an install replaced the user's pandas or failed beside a package that needs another
- `pyproject.toml` now states the lowest versions tested and no upper bound, and names numpy, which the package imports. pandas starts at 2.2.3. pydantic starts at 2.10.0, since 2.9.0 cannot build the report models, and fastapi at 0.133.0, the first that allows the starlette whose test client the tests use
- The repository's own runs stay on `uv.lock`, which keeps every version it had, so the committed results and the notebook are unchanged. The CI job `ranges` runs the tests on the lowest versions and on the newest
- pandas 2 holds the returns `run_grid` builds by row and pandas 3 by column, and sums in another order differ in the last digits, so under pandas 2 a reloaded sweep's report differed from the first one. `run_grid` now orders them by column, which leaves every result on the locked versions with the same bits. On the lowest versions a few statistics differ from those by less than 1e-14 of their value

## D071 A sentence of its own when PBO alone falls short
- Date: 2026-12-23
- On 48 settings with true Sharpe ratios from 1.66 to 1.95, 10 years and 100 simulated histories, 67 reports failed, always by PBO alone, and called the performance a likely artefact of the search. PBO asks whether the pick beats the other settings, so it is high as well when all are about equally good (METHODS.md Section 4)
- When PBO alone is red, the overall summary now says that picking the best setting added little or nothing over picking any of them, and when it alone is yellow, that it may have added little; both add that the settings may be equally good or equally lucky and that the p-values against buy and hold tell more. The dashboard shows the sentence and no p-values, so it names the section of the guide that prints them, for a sweep of the dashboard as well. A PBO between 0.10 and 0.30 still shows some gain from the pick, hence the weaker words
- Thresholds, colours and verdicts stay (D022, D041), and the stored reports keep their text (D032)

## D072 The DSR summary says when the settings differ by more than luck
- Date: 2026-12-23
- The threshold of the deflated Sharpe ratio takes the whole spread of the settings' Sharpe ratios as luck. With a useless grid in the same ledger, the summary of a good grid's report said that the luckiest setting reaches 2.41 by chance, where luck alone gives about 0.48
- The formula stays the paper's. The summary compares the threshold with the one that settings of one true Sharpe ratio would give, whose variance is about (1 - average correlation) / T (METHODS.md Section 5). Above twice that, it calls the threshold a bar, says that the settings differ by more than luck usually explains, and states what luck alone would give
- Twice, since in 2,000 simulated grids of 10 and 50 settings without a true difference and equally correlated the ratio reached 1.75 at most. Where the settings form two groups of near copies, such as an idea and its opposite, 4.3% of 6,000 simulated grids without skill are above twice, hence "usually". A higher line would miss good grids beside a useless one

## D073 What an import leaves out, refuses and names
- Date: 2026-12-23
- `Ticker.history()` writes a last row with a volume and no prices while the day is open, and the import refused the file. With `auto_adjust=False` that row has an open, high and low and no close. A last row without a close is now left out with a warning that names its date; an empty price anywhere else is still an error
- The package counts 252 rows a year, so prices with a bar on every day show yearly figures that are too small: a CAGR of 29.7% for BTC-USD where 45.8% is right. A file with more than 1.15 rows per weekday, about 300 a year, now gives one warning that says so. Counting weekdays keeps a short file of daily bars without a warning. The verdicts and p-values do not depend on the count
- A ticker with bars at weekends no longer sets the trading days of one without: SPY imported with BTC-USD had a gap warning for every weekend. Each is compared with tickers of its own kind
- A file whose rows are 5 days apart or more by the median is refused, since weekly and monthly bars gave a warning for each missing weekday and then a report
- A jump whose log return is within 0.05 of that of a 2:1, 3:1, 3:2, 4:1, 5:1, 7:1, 10:1 or 20:1 split, or of a reverse one, names the split in its warning. A true move of that size is named too, hence "possibly"

## D074 How strong a setting must be to pass
- Date: 2026-12-23
- A reader could not tell what a pass takes. `docs/pass_rates.py` runs the report on simulated searches of 50 settings whose best true Sharpe ratio is known, 200 histories for each of 5 strengths, 3 lengths and 2 kinds of grid, and `docs/pass_rates.txt` holds what it printed. The guide shows the table
- The shortest length is 6 years, the fewest a report takes
- These figures describe the report on made-up prices. They are no registered study, and no threshold was set or changed by them

## D075 A report from the returns of any backtester
- Date: 2026-12-23
- The checks ran only on strategies written for this engine, while most searches come from vectorbt, backtrader, backtesting.py, zipline or a user's own code. `backtest-lab report FILE` and `report_returns` now take a column of daily returns for each setting tried
- `build_report` and `report_returns` share one function, so the checks, thresholds and sentences are the same (D022, D041). The engine's reports keep their bytes: seven reports before and after are equal, those of the three registered searches rerun on SPY among them. On the same three, a report from the returns differs from the engine's only in the walk-forward figures after a pick, and every verdict is the same
- Those figures lack the cost of switching settings, which returns do not show, and the check's sentence says so. The annualized out-of-sample return is 7.54% instead of 7.55% for the moving average, 6.53% in both for momentum and -1.57% instead of -1.78% for the control
- Parameter sensitivity needs parameters. It is judged when the names give a full grid with a numeric parameter that varies, and left out otherwise. The engine rates a grid without one as yellow (D022), but here the lack may only be one of names, which says nothing about a strategy
- A benchmark is optional. With one, the report has the p-values of METHODS.md Section 8, at the settings of the registered tests (D043)
- Yearly figures count 252 days or the number given. No verdict depends on it: the walk-forward windows stay 1,260 and 252 rows, which are registered in days (D024). A note names a file whose rows a year are more than 15% from that number, such as bitcoin's at 252
- The report uses the days all columns share, the benchmark included, so that both are measured on the same days
- Schema 1.4 marks these reports and allows null for the parts they lack. The engine's stay at 1.3, since none of their fields changed
- The command takes 0.6 s to load, 0.56 s of it pandas, and 0.06 s for `--help`. It would take 0.9 s with yfinance and DuckDB, so `strategies` now loads them only for macro data. A report on 128 settings over 32 years with p-values takes 6 s

## D076 Percent and equity curves are told from returns by data
- Date: 2026-12-23
- Percent read as fractions make the yearly figures 100 times too large, and an equity curve read as returns has a Sharpe ratio of 95 by the median, so it passes checks for nothing. The lines below were set on 23 instruments from Yahoo (funds, bond and bill funds, 3x and inverse ETFs, volatile stocks, bitcoin, ether, dogecoin and the 3-month bill rate) and on three strategies over ten of them: about 4,900 histories of 1,512 days
- **Equity curve:** the correlation of a value with the one before is above 0.7 and the mean size of a value above 0.001. Returns reach 0.52 and curves start at 0.87, whether from 1, 100 or 10,000, or a running total from 0. Interest on cash is as steady as a curve and stays below 0.001 a day, the bound the engine has for cash rates (D051)
- **Percent:** a value of -1 or less, or a mean size above 0.08. Fractions reach 0.057, for a leveraged VIX fund. In percent, holding any instrument but bills and Treasuries of 1 to 3 years gives a day of -1 or a mean size of 0.12 at least
- **Either:** from 0.035 to 0.08 the file is read as fractions, with a note that names `--percent`. A fund of 1 to 3-year Treasuries in percent moves by 0.035 to 0.088, so it gets the note or is refused, while bitcoin (0.029 at most) and a 3x ETF on the Nasdaq (0.033) get none. A 3x semiconductor ETF in its wildest years (0.053) gets the note too, since no line parts the two
- With these lines no history in fractions is refused, except those that lose everything, and every curve is. Bill funds in percent, at 0.008 to 0.025, pass without a word, as do some strategies on the short Treasuries. The verdicts are then right, and the output shows the yearly return and volatility so that a reader can see the unit

## D077 A refusal shows the values, and a doubt is a note
- Date: 2026-12-23
- A hint that named one option led to wrong reports. A running return from 0 read with `--equity` gave 82.2% a year instead of 35.4%, growth factors read with `--percent` a Sharpe ratio of 2,169 instead of 0.47, and the interest of a money fund in percent read with `--equity` a volatility of 33% instead of 0.07%. The refusal now shows a column's first and last value, says what they look like and lists what a file may hold
- To refuse a right file is worse than to miss a note, so only values that no right file has are refused. The first form of these rules refused an account in ether opened at 1 in January 2018, whose shared days begin at 0.08, an account of 0.2 bitcoin, a setting whose one trade is on the last day, 2x a 3x semiconductor ETF and 3x solana. Tests hold such files
- The values are judged under every option. The histories of D076 were built again up to December 2026: 1,610 of 23 instruments (SPY, QQQ, IWM, EFA, EEM, GLD, TLT, IEF, SHY, BIL, SHV, TQQQ, SOXL, SQQQ, SH, UVXY, TSLA, GME, NVDA, bitcoin, ether, dogecoin and the 3-month bill rate), and 1,737 files with 5 to 8 settings of a moving-average, a momentum and a random strategy over ten of them, beside the instrument itself
- **Growth factors** without `--equity`: a mean distance from 1 of less than 0.08, or from 100 of less than 8, and a correlation with the day before of 0.7 or less. All 1,737 files are refused when 1 is added to their returns, and none in its right form. A column of returns is never near 1 or 100 on average, so one such column is enough
- **Growth factors with `--equity`:** a correlation of 0.7 or less, where that of accounts was 0.84 at least, and moves on more than 50 days. An account that moves on a few days at one end of the file has a low correlation too: in 100% of simulated accounts with 1 or 2 such days, 12% with 20 and 1% with 50. The file is refused if over half of the columns are like this, and a smaller number gets a note
- **An account that starts near 0** gets a note: all values are below 0.1, the bound for daily interest in percent (D051), or the middle column starts below 0.3 and ends above 1. None of 4,978 files of accounts opened at 1 on the first day, 200 days before it, or up to 27 years before it gets it. Of the running returns that start 200 days before the file, 1,597 of 1,644 reach 0 or less and are refused by that, 3 more get the note, and 44 are read as accounts
- **Moves of over 8% a day** on average are refused without an option, since percent is likely, and the refusal says how to state fractions: multiply by 100 and add `--percent`. With an option the unit is stated, so they get a note. The histories reach 5.7%
- **Two units:** a note names the column whose standard deviation is furthest from that of the middle column, if one is over 10 times the other. In files of one strategy the ratio is about 2 at most, and 6.3 in 579 files of settings that trade on 1 to 18% of the days, so none gets the note. With the instrument's returns 100 times too small, 1,737 of 1,737 and 553 of 579 get it. It is no refusal, since 79 of the 253 pairs of instruments are as far apart, such as a bill fund and any stock
- **Yearly return:** a note from 400% a year on. The highest was 151%, or 279% at 365 days a year, for a setting on dogecoin. Bonds in percent get the note from a true return of about 1.6% a year, and those below it pass as fractions without one, as D076 says. A Sharpe ratio draws no line: it is the same in percent, and bill funds in the right unit reach 12

## D078 Days left out are found by the year with the fewest rows
- Date: 2026-12-23
- A file without the days on which no setting held a position gave 9.8% a year instead of 8.65%, without a note. With more days left out, the note advised `--days-per-year`, which made the figures wrong and ended the note
- The note now comes when any 365 days hold over 10% fewer rows than the days a year, or the whole file over 10% more, and it names both causes: a day without a position is a row of 0, and `--days-per-year` is for a market open on other days. It replaces the 15% on the average of D075
- The line is set on the daily rows of 42 indices, funds, stocks and coins from Yahoo. The fewest rows in a year were 246 in the United States, 238 in Tokyo and Seoul, 235 in Mumbai and 230 in Shanghai, against a line of 227. Of 3,255 histories of 1,512 days 63 get the note, each with days that are missing: 41 of the Tel Aviv index, where Yahoo lacks some from 2017 on, and 22 with 1968, when New York closed on Wednesdays
- Of the files of D077 without their flat days, 1,230 of 1,232 that lost over 5% of their rows get it, where 592 did. One missing year of SPY's 33 always gets it, and one missing month does not

## D079 The output says that no column is a benchmark
- Date: 2026-12-23
- Without `--benchmark`, a column of buy and hold was read as a setting without a word: it could be the best setting, and it moved one check from fail to borderline in one file. The columns cannot tell what they are, so the option stays the only way to name a benchmark
- Without the option the output now says that all columns are read as settings and none as a benchmark. A setting's column whose whole name is one for a benchmark, such as `hold`, `Buy & Hold`, `SPY` or `^GSPC`, gets a note that names it and the option, also beside a benchmark that was named. The names are a list of 27 for buy and hold and for common index funds and indices of stocks

## D080 The sentence for PBO alone says what PBO measures
- Date: 2026-12-23
- The sentence of D071 said that picking the best setting added little or nothing over picking any of them. In a simulated file of 30 settings with PBO alone borderline, the picks of the walk-forward analysis had an out-of-sample Sharpe ratio of 1.59, against 0.82 for the mean of all settings, so it was untrue there. PBO counts how often a pick ranks in the lower half and says nothing about how much it earns over the mean
- The sentence now gives that share: in so many percent of the ways to split the history into two halves, the best setting of one half ranked in the lower half of the settings on the other. It is the same for red and yellow, since the number tells them apart. The rest of D071 stays, and so do the stored reports (D032)
