"""How often a search of 50 settings passes the report, by the true Sharpe ratio of its best
setting and the years of data. The table is in docs/GUIDE.md.

Usage: python docs/pass_rates.py REPORTS.jsonl > docs/pass_rates.txt

REPORTS.jsonl gets a line per report, and a run that was stopped goes on from it. The prices
and signals are made up: each day's move holds `edge` times its volatility times a signal known
at the close before, beside a drift worth a Sharpe ratio of 0.45, fat tails and volatility that
clusters. A setting is long or short by the sign of a smoothed signal, at the default costs.

- mined: 25 signals at 2 spans, of which one signal moves the prices.
- tuned: that signal seen with noise, at 10 spans and 5 thresholds.
"""

import json
import multiprocessing
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from backtest_lab.engine.backtest import Prices
from backtest_lab.strategies import MarketData
from backtest_lab.validation.report import build_report
from backtest_lab.validation.search import Grid, Param, run_grid
from backtest_lab.validation.selection import annualize, ranking_daily_sharpe

PATHS = range(1001, 1201)
YEARS = (6, 10, 25)  # 6 is the fewest a report takes
# By grid, the edges that give the best setting a true Sharpe ratio of about 0, 0.5, 1, 2 and 3
EDGES = {"mined": (0.0, 0.056, 0.099, 0.186, 0.273), "tuned": (0.0, 0.059, 0.105, 0.198, 0.295)}
TARGETS = (0.0, 0.5, 1.0, 2.0, 3.0)
PERSISTENCE = 0.94  # of a signal from one day to the next, a half-life of about 11 days
MAX_ROWS = 7000

type Job = tuple[str, float, int, int]  # grid, edge, years, path
type Vector = npt.NDArray[np.float64]


def autoregression(shocks: Vector, persistence: float) -> Vector:
    """x[t] = persistence * x[t-1] + shocks[t], from a start in its stationary state."""
    shocks[0] /= np.sqrt(1 - persistence**2)
    decay = pd.Series(shocks / (1 - persistence))
    decay.iloc[0] = shocks[0]
    return decay.ewm(alpha=1 - persistence, adjust=False).mean().to_numpy()


@cache
def signal(path: int, k: int) -> Vector:
    """Signal `k` of a path, of unit variance; the prices follow signal 0."""
    shocks = np.random.default_rng([path, 7, k]).standard_normal(MAX_ROWS)
    return autoregression(shocks * np.sqrt(1 - PERSISTENCE**2), PERSISTENCE)


def market(path: int, rows: int, edge: float) -> MarketData:
    rng = np.random.default_rng([path, 1])
    log_volatility = autoregression(rng.standard_normal(rows) * 0.17, 0.98)
    volatility = 0.0095 * np.exp(0.4 * (log_volatility - log_volatility.mean()))
    moves = rng.standard_t(5, (rows, 2)) / np.sqrt(5 / 3)
    known = np.concatenate([[0.0], signal(path, 0)[: rows - 1]])  # at the close before
    night = volatility * np.sqrt(0.25) * moves[:, 0]
    day = volatility * (np.sqrt(0.75) * moves[:, 1] + edge * known) + 0.45 / np.sqrt(252) * 0.0105
    close = np.cumsum(night + day)
    dates = pd.bdate_range("1998-01-01", periods=rows)
    frames = [pd.DataFrame({"XYZ": 100 * np.exp(log)}, dates) for log in (close - day, close)]
    return MarketData(Prices(open=frames[0], close=frames[1]))


@dataclass(frozen=True)
class SignOfSignal:
    """Long or short by the sign of a smoothed signal, flat within the threshold."""

    path: int
    k: int = 0
    span: int = 1
    threshold: float = 0.0
    noise: float = 0.0

    @property
    def warmup(self) -> int:
        return self.span - 1

    def weights(self, data: MarketData) -> pd.DataFrame:
        dates = data.prices.close.index
        noise = np.random.default_rng([self.path, 8, self.k]).standard_normal(MAX_ROWS)
        seen = pd.Series((signal(self.path, self.k) + self.noise * noise)[: len(dates)], dates)
        smooth = seen.rolling(self.span).mean()
        sign = pd.Series(np.sign(smooth), dates).where(~(smooth.abs() <= self.threshold), 0.0)
        return sign.to_frame("XYZ")


def grid(name: str, path: int) -> Grid:
    if name == "mined":
        return Grid.of({"k": range(25), "span": [1, 3]}, {"path": path}, categorical=["k"])
    axes: dict[str, list[Param]] = {
        "span": [1, 2, 3, 5, 8, 14, 25, 45, 80, 140],
        "threshold": [0.0, 0.3, 0.6, 0.9, 1.2],
    }
    return Grid.of(axes, {"path": path, "noise": 1.0})


def report(job: Job) -> tuple[Job, str, list[float]]:
    """A search's verdict and the Sharpe ratio of each of its settings."""
    name, edge, years, path = job
    settings = grid(name, path)
    warmup = max(dict(settings.axes)["span"])
    data = market(path, years * 252 + int(warmup), edge)
    trials = run_grid(SignOfSignal, settings, data, processes=1)
    assert len(trials.returns) == years * 252
    verdict = build_report(trials, data, "XYZ").overall.verdict
    return job, verdict, list(annualize(ranking_daily_sharpe(trials.returns)))


def main() -> None:
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"  # each process below has one CPU
    store = Path(sys.argv[1])
    lines = store.read_text(encoding="utf-8").splitlines() if store.exists() else []
    results = [json.loads(line) for line in lines]
    done = {tuple(job) for job, _, _ in results}
    jobs = [
        (name, edge, years, path)
        for name, edges in EDGES.items()
        for edge in edges
        for years in YEARS
        for path in PATHS
    ]
    left = [job for job in jobs if job not in done]
    with (
        multiprocessing.get_context("spawn").Pool() as pool,
        store.open("a", encoding="utf-8") as file,
    ):
        for result in pool.imap_unordered(report, left, chunksize=4):
            print(json.dumps(result), file=file, flush=True)
            results.append(json.loads(json.dumps(result)))

    cells = defaultdict(list)
    for (name, edge, years, _), verdict, sharpes in results:
        cells[name, edge, years].append((verdict, sharpes))
    print(f"{len(PATHS)} searches of 50 settings a cell: % pass / borderline / fail\n")
    print("grid   target  measured" + "".join(f"{f'{y} years':>22}" for y in YEARS))
    for name, edges in EDGES.items():
        for target, edge in zip(TARGETS, edges, strict=True):
            # A setting's mean over the longest samples stands for its true Sharpe ratio.
            longest = np.array([s for _, s in cells[name, edge, YEARS[-1]]])
            row = f"{name}  {target:6.1f}  {longest.mean(axis=0).max():8.2f}"
            for years in YEARS:
                verdicts = [v for v, _ in cells[name, edge, years]]
                shares = [
                    100 * verdicts.count(v) / len(verdicts) for v in ("green", "yellow", "red")
                ]
                row += f"{' / '.join(f'{s:.1f}'.removesuffix('.0') for s in shares):>22}"
            print(row)


if __name__ == "__main__":
    main()
