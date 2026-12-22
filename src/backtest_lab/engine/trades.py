"""The fills of a backtest and the table of trades they make (D067)."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

type Matrix = npt.NDArray[np.float64]
type Codes = npt.NDArray[np.int8]

REASONS = ("signal", "stop", "target", "end of data", "ruin")
STOP, TARGET, END, RUIN = 1, 2, 3, 4


@dataclass(frozen=True)
class Fills:
    """What a run traded: one row per price date, the first one flat, and one column per
    ticker ever held.

    On each day a position is sold at the open where `open_exit` names a level the open is
    through, then trades at the price `fill` to the weight `position`, or keeps its shares
    where `fill` is NaN, and is sold at the price `level` where `bar_exit` names one. The
    value is multiplied by `overnight` from the close to the open, by 1 - `cost` in the
    open's trades and by `intraday` - `paid` to the close.
    """

    open: Matrix
    close: Matrix
    fill: Matrix
    position: Matrix
    open_exit: Codes
    bar_exit: Codes
    level: Matrix
    locked: Codes  # the side of a sold position after each day, while its ticker stays flat
    overnight: Matrix
    cost: Matrix
    intraday: Matrix
    paid: Matrix
    borrow_rate: Matrix  # the fee of a night for each ticker
    rate: float  # fees and slippage per unit of traded notional
    columns: npt.NDArray[np.intp]  # where these tickers are among all of the market's

    def ruin(self) -> int:
        """The day the value reaches zero or below, or the number of days."""
        kept = self.intraday - self.paid
        over = (self.overnight <= 0) | (1 - self.cost <= 0) | (kept <= 0)
        over[0] = False
        return int(np.argmax(over)) if over.any() else len(over)

    def at_close(self) -> Matrix:
        """The weights at each close, after the day's move."""
        with np.errstate(invalid="ignore", divide="ignore"):
            price = np.where(np.isnan(self.fill), self.open, self.fill)
            end = self.position * (self.close / price) / (self.intraday - self.paid)[:, None]
        end = np.where((self.position != 0) & (self.bar_exit == 0), end, 0.0)
        end[self.ruin() :] = 0.0
        return end

    def entry_prices(self) -> Matrix:
        """The price of the fill that opened each position held at a close, NaN for none."""
        end, side = np.sign(self.at_close()), np.sign(self.position)
        opens = (side != 0) & (side != _previous(end))
        opened_at = pd.DataFrame(np.where(opens, self.fill, np.nan)).ffill().to_numpy()
        return np.where(end != 0, opened_at, np.nan)


def _previous(x: Matrix) -> Matrix:
    """Each row's previous row, zeros above the first."""
    return np.vstack([np.zeros((1, x.shape[1])), x[:-1]])


def trade_table(f: Fills, dates: pd.Index, tickers: pd.Index) -> pd.DataFrame:
    """The table `Result.trades` describes. `dates` are those of the rows after the first
    and `tickers` all of the market's."""
    n = len(f.position)
    ruin = f.ruin()
    after = np.where(np.arange(n) < ruin, f.overnight * (1 - f.cost) * (f.intraday - f.paid), 0.0)
    after[0] = 1.0
    # The run's value at the previous close, at the open and after the open's trades
    before = np.append(1.0, np.cumprod(after)[:-1])[:, None]
    at_open = before * f.overnight[:, None]
    traded = at_open * (1 - f.cost[:, None])
    position = f.position.copy()
    position[ruin + 1 :] = 0.0
    ruined_at_open = ruin < n and bool(f.overnight[ruin] <= 0 or f.cost[ruin] >= 1)
    if ruined_at_open:  # nothing is left to trade
        position[ruin] = 0.0

    filled = ~np.isnan(f.fill)
    price = np.where(filled, f.fill, f.open)
    start = _previous(f.at_close())
    was, side = np.sign(start), np.sign(position)
    sold, sold_later = f.open_exit != 0, f.bar_exit != 0
    ends = (was != 0) & (side != was)
    opens = (side != 0) & (side != was)
    resizes = (was != 0) & ~ends & filled
    # Trades are numbered by ticker, then date: the one held after each day's fill and the
    # one held before it.
    count = np.cumsum(opens, axis=0)
    now = count + np.append(0, np.cumsum(count[-1])[:-1]) - 1
    then = now - opens
    m = int(opens.sum())

    with np.errstate(invalid="ignore", divide="ignore"):
        value = before * start
        value_open = value * f.open / _previous(f.close)
        old = np.where(filled & ~sold, value_open * (price / f.open), value_open)
        new = position * traded
        # What a position earns until the day's fill, and what the one after it earns
        early = old - value - before * np.maximum(-start, 0.0) * f.borrow_rate
        # Nothing is sold at an open that ends the run.
        early -= f.rate * np.where(ends & (at_open > 0), np.abs(old), 0.0)
        early -= f.rate * np.where(resizes, np.abs(position * at_open - old), 0.0)
        late = new * (np.where(sold_later, f.level, f.close) / price - 1)
        late -= f.rate * np.where(opens, np.abs(position * at_open), 0.0)
        late -= f.rate * np.where(sold_later, np.abs(new * (f.level / price)), 0.0)
        bought = np.where(resizes, np.maximum(np.abs(new) - np.abs(old), 0.0), 0.0)

    def total(number: npt.NDArray[np.intp], x: Matrix, where: npt.NDArray[np.bool_]) -> Matrix:
        return np.bincount(number[where], weights=x[where], minlength=m)

    profit = total(then, early, was != 0) + total(now, late, side != 0)
    invested = total(now, np.abs(new), opens) + total(then, bought, resizes)

    first, last, column = (np.zeros(m, dtype=np.intp) for _ in range(3))
    exit_price, reason = np.zeros(m), np.zeros(m, dtype=np.intp)
    t, j = np.nonzero(opens)
    first[now[t, j]], column[now[t, j]] = t, j
    # A trade no fill ends is valued at the last close it is held at.
    t, j = np.nonzero(side)
    last[now[t, j]], exit_price[now[t, j]], reason[now[t, j]] = t, f.close[t, j], END
    t, j = np.nonzero(ends)
    last[then[t, j]], exit_price[then[t, j]] = t, np.where(sold, f.open, price)[t, j]
    reason[then[t, j]] = f.open_exit[t, j]
    t, j = np.nonzero(sold_later & (side != 0))
    last[now[t, j]], exit_price[now[t, j]], reason[now[t, j]] = t, f.level[t, j], f.bar_exit[t, j]
    reason[(last == ruin) & (ruined_at_open | (reason == END))] = RUIN

    table = pd.DataFrame(
        {
            "ticker": tickers[f.columns[column]],
            "direction": np.where(side[first, column] > 0, "long", "short"),
            "entry": dates[first - 1],
            "entry_price": price[first, column],
            "exit": dates[last - 1],
            "exit_price": exit_price,
            "days": last - first,
            "return": profit / invested,
            "profit": profit,
            "reason": np.array(REASONS)[reason],
        }
    )
    return table.iloc[np.argsort(first, kind="stable")].reset_index(drop=True)
