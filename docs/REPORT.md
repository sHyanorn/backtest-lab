# Credibility Report

The credibility report is one JSON document per parameter search. It runs every check in `METHODS.md` on the trials, gives each a verdict and a one-sentence plain-language summary, and compares the selected trial with buy and hold. The API returns it and the dashboard renders it. `backtest-lab report` makes one from the returns of any backtester (D075).

- Models: `src/backtest_lab/validation/report_schema.py` (pydantic)
- JSON Schema: [`report.schema.json`](report.schema.json), generated from the models; a test fails if the two differ. Regenerate with `uv run python -m backtest_lab.validation.report_schema > docs/report.schema.json`
- Builder: `backtest_lab.validation.report.build_report(trials, data, benchmark, settings, others)`. `data` must have the cash rate the trials were run with (D052). `others` holds the other sweeps on the same data, which the API passes; without it, a report counts the other sweeps in the ledger `run_grid` recorded the trials in, if any (METHODS.md Section 5, D048, D055). It raises when the trials, with those of the other sweeps, share fewer days than `Settings.min_days`, 1,512 with the defaults (one walk-forward window)
- Builder from returns: `backtest_lab.validation.returns.report_returns(returns, benchmark, percent, equity, days_per_year)`. Both builders end in `assemble`, which runs the checks

## From returns alone

A report from returns has `schema_version` `"1.4"`. What the returns cannot tell is `null`:

| Field | When |
|---|---|
| `costs`, `cash_rate` | Always: the returns are taken as net of costs |
| `checks.sensitivity` | The column names give no grid with a numeric parameter that varies (METHODS.md Section 7). `overall` then judges seven checks |
| `benchmark`, `series.benchmark`, `overall.benchmark_summary` | No benchmark was named |

`benchmark` has one field more, `p_values`: Hansen's consistent SPA p-value of all settings against the benchmark in Sharpe ratio (`sharpe_difference`) and in mean return (`mean_difference`), with a mean block of 10 days, 10,000 resamples and seed 0 (METHODS.md Section 8). `strategy.name` is `"returns"`, and columns that name no parameters are one axis, `setting`. The `walk_forward` summary says that the cost of switching settings is not charged. The dashboard does not show these reports.

## Conventions

- Sharpe ratios are annualized ($\sqrt{252}$ times daily) unless a field says otherwise, and every figure is computed on returns net of costs.
- `null` means undefined (a zero denominator, or a ratio that `METHODS.md` reports only for a positive denominator). The document never contains `NaN` or `Infinity`.
- Dates are ISO `YYYY-MM-DD`. Trial numbers index the grid in enumeration order, last axis fastest (D023).
- The same inputs give byte-identical JSON; there is no timestamp.
- A summary states each figure on the same side of its check's verdict thresholds as the value: percentages, Sharpe ratios against 0, and the minimum backtest length against the sample length. A probability reads 0% or 100% only when it is 0 or 1 (D042).
- `schema_version` changes whenever a field is added, removed or changes meaning.

## Top level

| Field | Content |
|---|---|
| `schema_version` | `"1.3"`, or `"1.4"` from returns alone. The registered demo reports are `"1.0"` (D032): one estimate of the independent trials, no `not_assessable` verdict (D041). Reports before 1.2 have no `cash_rate` and read as 0 (D052), and reports before 1.3 no `costs.borrow_bps`, which reads as 0 (D056) |
| `strategy` | Registry name or class name, fixed parameters, grid axes and their values, number of trials |
| `sample` | First and last date of the aligned trial returns, number of days, years ($T / 252$, or the days a year given for returns) |
| `costs` | Fees and slippage in basis points per side (D014), and `borrow_bps`, the yearly fee on the value of shorts: one rate or a rate per ticker (D056) |
| `cash_rate` | What capital outside positions earned each night, in the trials, the benchmark and walk-forward analysis alike: a daily rate, 0 for nothing, or the id of the series of daily rates, `"DGS3MO"` for the 3-month Treasury rate (D051, D052) |
| `selected` | Trial with the highest Sharpe over the whole sample, its parameters and its Section 1 metrics |
| `benchmark` | Buy and hold of one instrument over the same dates through the engine with the same costs, its metrics, and `difference` = selected minus benchmark for Sharpe, CAGR, maximum drawdown and volatility. A reference only: it takes no part in any verdict (D021) |
| `overall` | `verdict`: the worst verdict among the checks, with a check that is not assessable counted as yellow. `summary`: which checks fail, are borderline or cannot be assessed. `benchmark_summary`: the comparison with buy and hold, kept apart because passing the checks says the result is unlikely to come from the search alone, not that it beats the market |
| `checks` | The eight checks below, always in this order |
| `series` | Weekly equity and drawdown of the selected trial and of the benchmark |

## Checks

Every check has `title`, `verdict` (`green`, `yellow` or `red`), `summary` and `metrics`; some also have `details` for charts. Thresholds are fixed in D022. When fewer than 10 trials are effectively independent by the smaller of the two estimates, counted over the trials whose returns vary, a `pbo` or `deflated_sharpe` that would be green or yellow has the verdict `not_assessable`; a red one stays red. Their metrics are reported either way (D041).

| Key | Method | Verdict | `details` |
|---|---|---|---|
| `holdout` | Section 2.1, first 70% IS | Retention rule on OOS/IS Sharpe | Fraction, selected trial and parameters |
| `walk_forward` | Section 2.2, rolling 1260/252 days | Retention rule on walk-forward efficiency, OOS return positive | Each window: dates, selected trial, IS and OOS Sharpe |
| `purged_cv` | Section 3, K = 10, h = ceil(0.01 T) | Retention rule on test/train Sharpe | Each fold: dates, training size, selected trial, train and test Sharpe |
| `pbo` | Section 4, S = 16 | Green up to 0.10, yellow up to 0.30, red above | Histogram of the logits: 20 equal bins on $[-\ln N, \ln N]$; the ten left of 0 hold the logits at or below 0, which PBO counts |
| `deflated_sharpe` | Section 5 | Green from 0.95, yellow from 0.5, red below | none |
| `track_record` | Section 6, PSR(0) and MinTRL at $\alpha$ = 0.05 | Green from 0.95, yellow from 0.5, red below | none |
| `min_backtest_length` | Section 6, MinBTL with $\hat N$ | Green when the sample is at least MinBTL, else red | none |
| `sensitivity` | Section 7, radius 1 | Retention green from 0.75, yellow from 0.5, red below or when the best Sharpe is not positive; yellow when no ordered axis has more than one value | Heatmap |

Retention rule: green when the ratio is at least 0.5 and OOS performance is positive, yellow when the ratio is below 0.5 with positive OOS performance, red when OOS performance is not positive or the ratio is undefined.

`deflated_sharpe.metrics` gives the trials run (`n_trials`, with those of the other sweeps on the same data; the `pbo` and `deflated_sharpe` summaries say which sweeps these are, or that there is no ledger), the two estimates of the independent trials (`n_effective_correlation`, `n_effective_eigenvalue`) and the larger of them (`n_effective`), which DSR and MinBTL use.

Units worth noting: `deflated_sharpe.metrics.sharpe_variance` is the variance of the non-annualized Sharpe ratios across trials; `kurtosis` is raw (3 for normal returns); `walk_forward.metrics.is_return` and `oos_return` are annualized arithmetic returns ($252 \times$ mean); `track_record.metrics.min_track_record_years` and the MinBTL fields are in years.

### Heatmap

`sensitivity.details.heatmap` shows the annualized Sharpe over one or two ordered axes, by default the first two with more than one value, with every other parameter fixed at its value in the selected trial. `sharpe[y][x]` and `trials[y][x]` index the values of `y` and `x`; a one-axis heatmap has `y: null` and a single row. `best` is the selected trial's cell and `neighbours` lists the cells of its neighbourhood that lie in the slice. It is `null` when no ordered axis has more than one value.

## Series

Daily curves are downsampled to one point per calendar week to keep the file small, about 1,750 points for 33 years:

- `dates`: the last trading date of each week
- `equity`: wealth at that date, starting from 1 before the first date
- `drawdown`: the deepest daily drawdown within the week, so the chart keeps the maximum drawdown that a week-end sample would miss

Values are rounded to 6 decimal places. These series are derived from strategy returns; no raw prices are included (D003).
