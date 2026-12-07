"""Tests for SonCompensationEnv (v2)."""

import numpy as np
from stable_baselines3.common.env_checker import check_env

from son.config import (
    CLEAN_GAIN_BANK_PATH,
    DATA_DIR,
    GAIN_BANK_TEST_SEEDS,
    GAIN_BANK_TRAIN_SEEDS,
    NUM_CELLS,
)
from son.envs import SonCompensationEnv
from son.gain_bank import load_gain_bank


def test_all_8_gain_banks_valid():
    for seed in (*GAIN_BANK_TRAIN_SEEDS, *GAIN_BANK_TEST_SEEDS):
        bank, outdoor_idx = load_gain_bank(DATA_DIR / f"gain_bank_seed{seed}.npz")
        assert outdoor_idx is not None and len(outdoor_idx) > 50
        for arr in bank.values():
            assert arr.shape == (len(outdoor_idx), NUM_CELLS)


def test_env_passes_sb3_check_env():
    bank, _ = load_gain_bank(CLEAN_GAIN_BANK_PATH)
    env = SonCompensationEnv([bank])
    check_env(env, warn=True)


def test_env_supports_single_cell_and_site_outages():
    bank, _ = load_gain_bank(CLEAN_GAIN_BANK_PATH)
    env = SonCompensationEnv([bank])

    obs, info = env.reset(seed=42, options={"cell_idx": 4})
    assert obs.shape == (4 * NUM_CELLS,)
    assert np.sum(obs[:NUM_CELLS]) == 1.0
    assert obs[4] == 1.0
    assert info["failed_cells"] == ["Site1_Sec1"]

    obs, info = env.reset(seed=42, options={"site_id": 0})
    assert np.sum(obs[:NUM_CELLS]) == 3.0
    assert np.all(obs[:3] == 1.0)
    assert info["failed_cells"] == ["Site0_Sec0", "Site0_Sec1", "Site0_Sec2"]
