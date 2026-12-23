from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backtest_lab.data.store import write_parquet_atomic
from backtest_lab.validation.demo import COSTS, END, SEARCHES, SETTINGS, START, load_sample, main
from tests.factories import price_frame


def test_searches_match_the_pre_registration() -> None:
    # D021: fixed before any real-data run
    grids = {s.name: s.grid for s in SEARCHES}
    assert [len(g) for g in grids.values()] == [128, 34, 100]
    ma = dict(grids["ma_crossover"].axes)
    assert ma["fast"] == (5, 10, 15, 20, 25, 30, 40, 50)
    assert ma["slow"] == (60, 80, 100, 120, 150, 180, 200, 250)
    assert dict(grids["momentum"].axes)["lookback"] == tuple(range(42, 379, 21))
    assert dict(grids["random_signal"].fixed) == {"ticker": "SPY", "hold": 5}
    assert all(dict(g.fixed)["ticker"] == "SPY" for g in grids.values())
    # D014's costs, and no borrow fee, which D021 predates (D056)
    assert asdict(COSTS) == {"fee_bps": 1.0, "slippage_bps": 5.0, "borrow_bps": 0.0}
    assert START.strftime("%Y-%m-%d") == "1993-01-29"
    assert END.strftime("%Y-%m-%d") == "2026-10-30"
    assert asdict(SETTINGS) == {
        "holdout_fraction": 0.7,
        "is_days": 1260,
        "oos_days": 252,
        "anchored": False,
        "folds": 10,
        "embargo": None,  # ceil(0.01 T)
        "blocks": 16,
        "radius": 1,
        "alpha": 0.05,
        "days_per_year": 252,
    }


def _store(root: Path, n: int, start: str) -> pd.DataFrame:
    df = price_frame(n=n, start=start)
    write_parquet_atomic(
        df.reset_index().assign(ticker="SPY"), root / "raw" / "prices" / "SPY.parquet"
    )
    return df


def test_load_sample_slices_and_adjusts(tmp_path: Path) -> None:
    df = _store(tmp_path, n=40, start="2024-01-02")
    start, end = df.index[5], df.index[30]
    data = load_sample(tmp_path, "SPY", start, end)
    close = data.prices.close["SPY"]
    assert close.index[0] == start and close.index[-1] == end
    np.testing.assert_allclose(close.to_numpy(), df["adj_close"].loc[start:end].to_numpy())
    factor = (df["adj_close"] / df["close"]).loc[start:end]
    np.testing.assert_allclose(
        data.prices.open["SPY"].to_numpy(), (df["open"].loc[start:end] * factor).to_numpy()
    )


def test_load_sample_needs_the_whole_sample(tmp_path: Path) -> None:
    df = _store(tmp_path, n=40, start="2024-01-02")
    with pytest.raises(ValueError, match="does not cover"):
        load_sample(tmp_path, "SPY", df.index[0] - pd.Timedelta(days=1), df.index[-1])


def test_a_rerun_needs_its_own_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The registered results are never written over (D032).
    monkeypatch.chdir(tmp_path)
    registered = tmp_path / "results" / "demo" / "ma_crossover.json"
    registered.parent.mkdir(parents=True)
    registered.write_text("{}\n", encoding="utf-8")
    with pytest.raises(SystemExit) as info:
        main([])
    assert info.value.code == 2
    assert [p.name for p in registered.parent.iterdir()] == ["ma_crossover.json"]
    assert registered.read_text(encoding="utf-8") == "{}\n"
