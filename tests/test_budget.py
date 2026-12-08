"""Phase M: evaluation-budget accounting tests."""

import numpy as np

from son.baselines import (
    best_of_many,
    coordinate_descent,
    random_search,
    simulated_annealing,
)
from son.config import CLEAN_GAIN_BANK_PATH, FAILED_POWER_DBM, NUM_CELLS, POWER_MAX_DBM, POWER_MIN_DBM
from son.gain_bank import load_gain_bank


def _bank_and_mask():
    bank, _ = load_gain_bank(CLEAN_GAIN_BANK_PATH)
    mask = np.zeros(NUM_CELLS, dtype=bool)
    mask[1] = True
    return bank, mask


def test_random_search_counts_exact_budget():
    bank, mask = _bank_and_mask()
    result = random_search(bank, mask, budget=7, seed=0, checkpoints=(3, 7))
    assert result.n_evaluations == 7
    assert set(result.curve) == {3, 7}
    assert 0.0 <= result.best_kpi["qos_outage_pct"] <= 100.0


def test_coordinate_descent_never_exceeds_budget():
    bank, mask = _bank_and_mask()
    result = coordinate_descent(bank, mask, budget=12, checkpoints=(5, 12))
    assert 1 <= result.n_evaluations <= 12
    assert all(b <= result.n_evaluations for b in result.curve)
    assert 0.0 <= result.best_kpi["qos_outage_pct"] <= 100.0


def test_simulated_annealing_counts_exact_budget():
    bank, mask = _bank_and_mask()
    result = simulated_annealing(bank, mask, budget=10, seed=0, checkpoints=(5, 10))
    assert result.n_evaluations == 10
    assert set(result.curve) == {5, 10}


def test_best_of_many_is_a_budgeted_random_search():
    bank, mask = _bank_and_mask()
    result = best_of_many(bank, mask, budget=20, seed=0, checkpoints=(20,))
    assert result.n_evaluations == 20
    assert set(result.curve) == {20}


def test_power_levels_are_inside_configured_range():
    from son.baselines import POWER_LEVELS

    assert min(POWER_LEVELS) >= POWER_MIN_DBM
    assert max(POWER_LEVELS) <= POWER_MAX_DBM
    assert FAILED_POWER_DBM < POWER_MIN_DBM
