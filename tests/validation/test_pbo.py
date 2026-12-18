import itertools
import math
import tracemalloc

import numpy as np
import pytest

from backtest_lab.validation import pbo
from backtest_lab.validation.pbo import cscv, n_combinations, selection_logits
from backtest_lab.validation.selection import daily_sharpe_ratios


def _noise(seed: int) -> np.ndarray:
    return 0.01 * np.random.default_rng(seed).standard_normal((1000, 100))


def test_ranking_example_from_the_paper() -> None:
    # Section 2.1: R = (0.5, 1.1, 0.7) ranks (1, 3, 2); R-bar = (0.6, 0.7, 1.3) ranks (1, 2, 3)
    logits = selection_logits(np.array([[0.5, 1.1, 0.7]]), np.array([[0.6, 0.7, 1.3]]))
    assert logits.tolist() == [0.0]  # n* = 2, omega = 2/4


def test_ties_take_the_first_winner_and_average_ranks() -> None:
    # winner is column 0; OOS ranks of (1, 1, 0) are (2.5, 2.5, 1)
    logits = selection_logits(np.array([[1.0, 1.0, 0.0]]), np.array([[1.0, 1.0, 0.0]]))
    assert logits[0] == pytest.approx(math.log(2.5 / 1.5))


@pytest.mark.parametrize(("s", "c"), [(12, 924), (16, 12_870), (24, 2_704_156)])
def test_number_of_combinations(s: int, c: int) -> None:
    assert n_combinations(s) == c


def _two_blocks(first: tuple[float, ...], second: tuple[float, ...]) -> np.ndarray:
    # each column n in a block is (a_n, a_n + 0.02), so all columns share one std
    rows = [first, tuple(a + 0.02 for a in first), second, tuple(a + 0.02 for a in second)]
    return np.array(rows)


def test_persistent_extreme() -> None:
    result = cscv(_two_blocks((0.01, 0.02, 0.03), (0.01, 0.02, 0.03)), blocks=2)
    np.testing.assert_allclose(result.logits, [math.log(3)] * 2)
    assert result.pbo == 0.0


def test_reversed_extreme() -> None:
    result = cscv(_two_blocks((0.01, 0.02, 0.03), (0.03, 0.02, 0.01)), blocks=2)
    np.testing.assert_allclose(result.logits, [-math.log(3)] * 2)
    assert result.pbo == 1.0
    assert result.prob_oos_loss == 0.0


def test_a_winner_at_the_oos_median_counts_as_overfit() -> None:
    # Odd N: each IS winner ranks 2 of 3 OOS, so lambda = 0, which counts (METHODS Section 4)
    result = cscv(_two_blocks((0.01, 0.02, 0.03), (0.01, 0.03, 0.02)), blocks=2)
    assert result.logits.tolist() == [0.0, 0.0]
    assert result.pbo == 1.0


def test_union_sharpe_matches_direct_computation() -> None:
    x = np.random.default_rng(0).normal(0.0005, 0.01, (103, 5))  # 103 = 6 x 17 + 1
    result = cscv(x, blocks=6)
    blocks = x[1:].reshape(6, 17, 5)
    for c, chosen in enumerate(itertools.combinations(range(6), 3)):
        rest = [b for b in range(6) if b not in chosen]
        is_sr = daily_sharpe_ratios(np.concatenate(blocks[list(chosen)]))
        oos_sr = daily_sharpe_ratios(np.concatenate(blocks[rest]))
        winner = int(np.argmax(is_sr))
        assert result.winners[c] == winner
        assert result.is_daily_sharpe[c] == pytest.approx(is_sr[winner], rel=1e-12)
        assert result.oos_daily_sharpe[c] == pytest.approx(oos_sr[winner], rel=1e-12)


def test_degenerate_columns_rank_as_zero_without_warnings() -> None:
    x = np.random.default_rng(1).normal(0.0, 0.01, (64, 4))
    x[:, 0] = 0.0
    x[:, 1] = 0.01  # constant: zero variance, not a huge Sharpe from rounding
    with np.errstate(all="raise"):
        result = cscv(x, blocks=4)
    assert np.isfinite(result.logits).all()
    assert (np.abs(result.is_daily_sharpe) < 10).all()


def test_a_flat_trial_ranks_below_positive_sharpe_ratios() -> None:
    # D020: a flat trial has no Sharpe ratio and ranks as 0, so it never wins in sample
    # while another trial's Sharpe ratio is positive.
    x = np.random.default_rng(2).normal(0.004, 0.01, (64, 4))
    x[:, 0] = 0.0
    result = cscv(x, blocks=4)
    assert (result.is_daily_sharpe > 0).all()
    assert (result.winners != 0).all()


def test_random_control() -> None:
    # Expected PBO is 0.5 for even N; one seed is noisy, so average seeds 0-99.
    mean = np.mean([cscv(_noise(seed), blocks=16).pbo for seed in range(100)])
    assert 0.42 <= mean <= 0.58


@pytest.mark.parametrize("seed", range(10))
def test_planted_edge(seed: int) -> None:
    result = cscv(_noise(seed) + np.linspace(0, 0.002, 100), blocks=16)
    assert result.pbo < 0.1


def test_memory_stays_below_one_matrix_of_combinations_by_trials() -> None:
    # A report also counts earlier sweeps (D048), so N has no cap: CSCV must not hold
    # 12,870 x N values at once.
    x = 0.01 * np.random.default_rng(0).standard_normal((320, 200))
    tracemalloc.start()
    try:
        cscv(x, blocks=16)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < n_combinations(16) * x.shape[1] * x.itemsize


@pytest.mark.parametrize("chunk", [1, 7, 12_870])
def test_results_do_not_depend_on_the_chunk_size(
    chunk: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = np.round(np.random.default_rng(4).normal(0, 2, (320, 40))) / 100  # many ties
    want = cscv(x, blocks=16)
    monkeypatch.setattr(pbo, "CHUNK", chunk)
    got = cscv(x, blocks=16)
    for field in ("logits", "winners", "is_daily_sharpe", "oos_daily_sharpe"):
        np.testing.assert_array_equal(getattr(got, field), getattr(want, field))


def test_identical_trials_tie_in_every_split() -> None:
    # Block sums are added in block order. A matrix product orders them by its shapes,
    # which gave some identical columns a different last bit.
    x = np.repeat(_noise(5)[:320, :1], 300, axis=1)
    result = cscv(x, blocks=16)
    assert (result.winners == 0).all()
    assert (result.logits == 0).all()


def test_trials_equal_on_a_union_tie_there() -> None:
    # Trials 0 and 1 differ only in the last block, so they tie on every union without it:
    # the first wins in sample and out-of-sample ranks are averaged (METHODS Section 4).
    a = [0.005, 0.01, 0.005, -0.011, 0.011, 0.006, -0.003, 0.008, 0.006, 0.005, 0.002, 0.007]
    b = [*a[:9], -0.005, 0.0, -0.003]
    c = [0.007, 0.001, -0.002, -0.007, -0.002, 0.001, -0.002, 0.014, 0.011, -0.026, -0.018, -0.001]
    result = cscv(np.column_stack([a, b, c]), blocks=4)
    assert result.winners.tolist() == [0] * 6
    np.testing.assert_allclose(result.logits, np.log([3, 3, 5 / 3, 3, 5 / 3, 5 / 3]))
    assert result.pbo == 0.0


def test_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="even"):
        cscv(_noise(0), blocks=15)
    with pytest.raises(ValueError, match="two rows"):
        cscv(_noise(0)[:20], blocks=16)
