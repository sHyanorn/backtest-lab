"""Combinatorially symmetric cross-validation (CSCV) and the probability of backtest
overfitting (PBO), METHODS.md Section 4."""

import itertools
import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from backtest_lab.engine.metrics import ZERO_TOL
from backtest_lab.validation.selection import Matrix

CHUNK = 64  # combinations evaluated at a time, to bound memory (D017)


def n_combinations(blocks: int) -> int:
    return math.comb(blocks, blocks // 2)


def selection_logits(is_perf: Matrix, oos_perf: Matrix) -> Matrix:
    """Logit of the OOS relative rank of each row's IS winner.

    Rows are combinations, columns trials. The winner is the first column with the
    highest IS value; OOS ranks run from 1 (worst) to N with ties averaged.
    """
    rows = np.arange(len(is_perf))
    winner = np.argmax(is_perf, axis=1)
    value = oos_perf[rows, winner][:, None]
    rank = (oos_perf < value).sum(axis=1) + ((oos_perf == value).sum(axis=1) + 1) / 2
    omega = rank / (is_perf.shape[1] + 1)
    return np.asarray(np.log(omega / (1 - omega)), dtype=np.float64)


def _union_sum(blocks: npt.NDArray[np.intp], values: Matrix) -> Matrix:
    """Sum of `values` (one row per block) over each union of blocks (rows of `blocks`),
    added in block order. A matrix product lets BLAS choose the order by the shapes, so
    identical columns could differ in the last bit and stop tying."""
    out = values[blocks[:, 0]]
    for j in range(1, blocks.shape[1]):
        out += values[blocks[:, j]]
    return out


def _union_daily_sharpe(
    blocks: npt.NDArray[np.intp], length: int, means: Matrix, m2: Matrix
) -> Matrix:
    """Daily Sharpe ratio of each column over each union of blocks (rows of `blocks`).

    Uses only the blocks' means and sums of squared deviations `m2`, added in block order,
    so columns equal on a union get equal values there, and a constant column has zero
    variance up to rounding instead of the cancellation error of raw sums of squares.
    """
    k = blocks.shape[1]
    mean = _union_sum(blocks, means) / k
    spread = (means[blocks[:, 0]] - mean) ** 2
    for j in range(1, k):
        spread += (means[blocks[:, j]] - mean) ** 2
    std = np.sqrt((_union_sum(blocks, m2) + length * spread) / (k * length - 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        sr = np.where(std >= ZERO_TOL, mean / std, np.nan)
    return np.nan_to_num(sr, nan=0.0)  # a NaN Sharpe ranks as 0


@dataclass(frozen=True)
class CSCV:
    logits: Matrix  # one per combination
    is_daily_sharpe: Matrix  # IS Sharpe of each combination's winner
    oos_daily_sharpe: Matrix  # OOS Sharpe of the same trial
    winners: npt.NDArray[np.intp]  # the IS winner (trial) of each combination
    n_trials: int
    n_blocks: int

    @property
    def pbo(self) -> float:
        return float(np.mean(self.logits <= 0))

    @property
    def degradation_slope(self) -> float | None:
        """OLS slope of OOS on IS Sharpe across combinations; descriptive only."""
        x = self.is_daily_sharpe - self.is_daily_sharpe.mean()
        sxx = float(x @ x)
        return float(x @ self.oos_daily_sharpe) / sxx if sxx > 0 else None

    @property
    def prob_oos_loss(self) -> float:
        return float(np.mean(self.oos_daily_sharpe < 0))


def cscv(returns: npt.ArrayLike, blocks: int) -> CSCV:
    """CSCV over all C(S, S/2) splits of S contiguous blocks, `CHUNK` splits at a time; the
    earliest T mod S rows are dropped."""
    x = np.asarray(returns, dtype=np.float64)
    if x.ndim != 2 or blocks < 2 or blocks % 2:
        raise ValueError("need a 2-D matrix and an even number of blocks")
    t, n = x.shape
    length = t // blocks
    if length < 2 or n < 2:
        raise ValueError("need at least two rows per block and two trials")
    split = x[t - blocks * length :].reshape(blocks, length, n)
    means = split.mean(axis=1)
    m2 = ((split - means[:, None, :]) ** 2).sum(axis=1)

    halves = list(itertools.combinations(range(blocks), blocks // 2))
    chosen = np.array(halves)
    rest = np.array([[b for b in range(blocks) if b not in half] for half in halves])
    logits, is_sr, oos_sr = (np.full(len(halves), np.nan) for _ in range(3))
    winners = np.empty(len(halves), dtype=np.intp)
    for lo in range(0, len(halves), CHUNK):
        out = slice(lo, lo + CHUNK)
        is_perf = _union_daily_sharpe(chosen[out], length, means, m2)
        oos_perf = _union_daily_sharpe(rest[out], length, means, m2)
        rows, winner = np.arange(len(is_perf)), np.argmax(is_perf, axis=1)
        logits[out], winners[out] = selection_logits(is_perf, oos_perf), winner
        is_sr[out], oos_sr[out] = is_perf[rows, winner], oos_perf[rows, winner]
    return CSCV(
        logits=logits,
        is_daily_sharpe=is_sr,
        oos_daily_sharpe=oos_sr,
        winners=winners,
        n_trials=n,
        n_blocks=blocks,
    )
