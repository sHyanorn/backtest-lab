# Tasks

## M0 Setup
- [x] Initialize a Python 3.14 project with uv; configure ruff, mypy strict mode and pytest
- [x] Package structure `src/backtest_lab/{data,engine,strategies,validation,api}`
- [x] CI: lint, type checking, tests

## M1 Data layer
- [x] Price data fetching (yfinance) with retries and caching
- [x] Macro data fetching (H.15 and the BLS API, D062, D063)
- [x] Parquet storage and DuckDB query wrapper
- [x] Data quality checks with a report
- [x] Weekly update via GitHub Actions

## M2 Backtest engine
- [x] Vectorized engine: signals fill with a one-day delay
- [x] Transaction costs and slippage
- [x] Performance metrics, cross-checked against existing libraries
- [x] Look-ahead bias detection test
- [x] Four example strategies

## M3 Anti-overfitting methods
- [x] Complete METHODS.md
- [x] Parameter grid search (multiprocess), recording all trials
- [x] In-sample/out-of-sample split and walk-forward analysis
- [x] Purged and embargoed K-fold
- [x] Combinatorially symmetric cross-validation (CSCV) and PBO
- [x] Deflated Sharpe ratio, probabilistic Sharpe ratio, minimum backtest length
- [x] Parameter sensitivity analysis
- [x] Control test with a random-signal strategy
- [x] Credibility report generation (JSON)

## M4 API
- [x] FastAPI endpoints
- [x] Background jobs for parameter search, with progress queries
- [x] API tests

## M5 Dashboard
- [x] Vite + React + TypeScript setup
- [x] Strategy selection and parameter settings
- [x] Equity and drawdown charts, heatmap, credibility report cards
- [x] Static mode: read precomputed JSON
- [x] Deploy to GitHub Pages

## M6 Presentation
- [x] Demo notebook tells the core story
- [x] English README and screenshots
- [x] Tidy up DECISIONS.md

## M7 Tests against buy and hold on new samples
- [x] Register the tests (D043) and their formulas (METHODS.md Section 8)
- [x] Returns-only market with next-close fills
- [x] Fama/French daily factors
- [x] Reality Check, SPA and StepM
- [x] Registered study runner
- [x] Run the registered tests and commit the results
- [x] Report them in README and DEMO.md

## M8 Reports on the returns of any backtester
- [x] One function builds every report, from the engine or from returns (D075)
- [x] Read, check and refuse returns, percent and equity curves (D076)
- [x] The command `backtest-lab report`
- [x] Try it on searches of vectorbt, backtrader and backtesting.py
- [x] Guide and README
