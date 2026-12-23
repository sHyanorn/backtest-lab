"""Performance metrics as defined in METHODS.md Section 1."""

import numpy as np
import numpy.typing as npt
import pandas as pd

ANNUALIZATION = 252  # trading days a year, unless a caller counts others (D075)
ZERO_TOL = 1e-12  # a standard deviation below this counts as zero (D020)

type Returns = pd.Series | npt.ArrayLike


def _array(returns: Returns) -> npt.NDArray[np.float64]:
    r = np.asarray(returns, dtype=np.float64)
    if r.ndim != 1:
        raise ValueError("returns must be one-dimensional")
    if not np.isfinite(r).all():
        raise ValueError("returns must be finite")
    return r


def _ratio(num: float, den: float) -> float:
    return float(num / den) if den >= ZERO_TOL else float("nan")


def cagr(returns: Returns, days_per_year: int = ANNUALIZATION) -> float:
    r = _array(returns)
    if len(r) == 0:
        return float("nan")
    wealth = float(np.prod(1 + r))
    return wealth ** (days_per_year / len(r)) - 1 if wealth > 0 else float("nan")


def annual_volatility(returns: Returns, days_per_year: int = ANNUALIZATION) -> float:
    r = _array(returns)
    if len(r) < 2:
        return float("nan")
    s = float(np.std(r, ddof=1))
    return 0.0 if s < ZERO_TOL else float(s * np.sqrt(days_per_year))


def sharpe(returns: Returns, risk_free: float = 0.0, days_per_year: int = ANNUALIZATION) -> float:
    excess = _array(returns) - risk_free
    if len(excess) < 2:
        return float("nan")
    return float(np.sqrt(days_per_year)) * _ratio(
        float(excess.mean()), float(np.std(excess, ddof=1))
    )


def downside_deviation(
    returns: Returns, target: float = 0.0, days_per_year: int = ANNUALIZATION
) -> float:
    r = _array(returns)
    if len(r) == 0:
        return float("nan")
    shortfall = np.minimum(r - target, 0.0)
    return float(np.sqrt(days_per_year) * np.sqrt(np.mean(shortfall**2)))


def sortino(returns: Returns, target: float = 0.0, days_per_year: int = ANNUALIZATION) -> float:
    r = _array(returns)
    if len(r) == 0:
        return float("nan")
    mean = days_per_year * float(np.mean(r - target))
    return _ratio(mean, downside_deviation(r, target, days_per_year))


def drawdown_curve(
    returns: Returns,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Wealth after each return and its drawdown from the highest wealth so far; the
    starting wealth of 1 is a peak."""
    wealth = np.cumprod(1 + _array(returns))
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    return wealth, wealth / peak - 1


def max_drawdown(returns: Returns) -> float:
    _, drawdown = drawdown_curve(returns)
    return float(np.min(drawdown, initial=0.0))


def calmar(returns: Returns, days_per_year: int = ANNUALIZATION) -> float:
    mdd = max_drawdown(returns)
    return _ratio(cagr(returns, days_per_year), abs(mdd))


def summarize(returns: Returns, days_per_year: int = ANNUALIZATION) -> dict[str, float]:
    return {
        "cagr": cagr(returns, days_per_year),
        "annual_volatility": annual_volatility(returns, days_per_year),
        "sharpe": sharpe(returns, days_per_year=days_per_year),
        "sortino": sortino(returns, days_per_year=days_per_year),
        "max_drawdown": max_drawdown(returns),
        "calmar": calmar(returns, days_per_year),
    }
