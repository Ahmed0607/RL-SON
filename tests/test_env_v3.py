"""Tests for the Phase N discrete-action environment ``SonCompensationEnvV3``."""

import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from son.config import (
    CLEAN_GAIN_BANK_PATH,
    DATA_DIR,
    NUM_CELLS,
    POWER_MAX_DBM,
    POWER_MIN_DBM,
    TILT_LEVELS,
)
from son.envs_v3 import OBS_DIM_V3, POWER_LEVELS_V3, REWARD_OPTIONS, SonCompensationEnvV3
from son.gain_bank import load_gain_bank


@pytest.fixture(scope="module")
def bank():
    gain_bank, _ = load_gain_bank(CLEAN_GAIN_BANK_PATH)
    return gain_bank


def test_env_v3_passes_sb3_check_env(bank):
    env = SonCompensationEnvV3([bank])
    check_env(env, warn=True)


def test_action_space_is_multidiscrete(bank):
    env = SonCompensationEnvV3([bank])
    from gymnasium import spaces

    assert isinstance(env.action_space, spaces.MultiDiscrete)
    assert list(env.action_space.nvec) == [5] * NUM_CELLS + [6] * NUM_CELLS
    assert env.observation_space.shape == (OBS_DIM_V3,)


def test_obs_shape_and_range(bank):
    env = SonCompensationEnvV3([bank])
    obs, info = env.reset(seed=42, options={"cell_idx": 4})
    assert obs.shape == (OBS_DIM_V3,)
    assert np.all(obs >= -1.0) and np.all(obs <= 1.0)
    assert np.isclose(np.sum(obs[:NUM_CELLS]), 1.0)
    assert info["failed_cells"] == ["Site1_Sec1"]
    # failed-cell power observation is the -1 sentinel
    assert obs[NUM_CELLS * 2 + 4] == -1.0


def test_failed_cell_actions_are_ignored(bank):
    env = SonCompensationEnvV3([bank])
    env.reset(seed=7, options={"failed_mask": np.array([True] + [False] * (NUM_CELLS - 1))})
    baseline_tilt = float(env.tilts[0])
    action = np.array(
        [len(env.tilt_levels) - 1] * NUM_CELLS + [len(POWER_LEVELS_V3) - 1] * NUM_CELLS
    )
    env.step(action)
    assert env.tilts[0] == baseline_tilt  # tilt of a failed cell is untouched
    assert env.powers[0] == -100.0
    # healthy cells did move to the max tilt/power levels
    assert env.powers[1] == POWER_LEVELS_V3[-1]


def test_best_of_episode_tracking(bank):
    env = SonCompensationEnvV3([bank])
    rng = np.random.default_rng(0)
    env.reset(seed=3, options={"cell_idx": 0})
    qos = []
    for _ in range(env.max_steps):
        _, _, _, _, info = env.step(env.action_space.sample())
        qos.append(info["qos_outage_pct"])
    assert info["best_qos_outage_pct"] <= min(qos) + 1e-6
    snap = env.best_snapshot()
    assert snap["tilts"].shape == (NUM_CELLS,)
    assert snap["powers"].shape == (NUM_CELLS,)


@pytest.mark.parametrize("reward", REWARD_OPTIONS)
def test_reward_variants_are_finite(bank, reward):
    env = SonCompensationEnvV3([bank], reward=reward)
    env.reset(seed=11, options={"site_id": 0})
    total = 0.0
    for _ in range(env.max_steps):
        _, r, terminated, truncated, _ = env.step(env.action_space.sample())
        assert np.isfinite(r)
        total += r
    assert np.isfinite(total)


def test_double_outage_and_ue_fraction_options(bank):
    env = SonCompensationEnvV3([bank], double_outage_prob=1.0)
    _, info = env.reset(seed=5)
    assert len(info["failed_cells"]) == 2

    env2 = SonCompensationEnvV3([bank])
    _, info2 = env2.reset(seed=5, options={"cell_idx": 0, "ue_fraction": 0.5})
    n_full = next(iter(bank.values())).shape[0]
    assert 0 < info2["n_ues"] <= n_full
    assert info2["n_ues"] == int(round(0.5 * n_full))


def test_explicit_ue_indices_are_used(bank):
    env = SonCompensationEnvV3([bank])
    n_full = next(iter(bank.values())).shape[0]
    idx = np.arange(0, n_full, 2)
    _, info = env.reset(seed=3, options={"cell_idx": 0, "ue_indices": idx})
    assert info["n_ues"] == len(idx)


def test_detected_and_physical_masks_can_differ(bank):
    env = SonCompensationEnvV3([bank])
    control = np.zeros(NUM_CELLS, dtype=bool)
    control[0] = True
    physical = np.zeros(NUM_CELLS, dtype=bool)
    physical[1] = True
    _, info = env.reset(
        seed=1, options={"failed_mask": control, "physical_failed_mask": physical}
    )
    assert info["failed_cells"] == ["Site0_Sec0"]

    action = np.array([4] * NUM_CELLS + [5] * NUM_CELLS)
    env.step(action)
    assert env.powers[1] == -100.0  # physically failed cell stays off
    assert env.powers[0] == 40.0  # false alarm keeps its power, unadjusted
    assert env.powers[2] == 48.0  # healthy cell received the command


def test_validation_banks_load_and_run(bank):
    for seed in (401, 402, 403):
        val_bank, _ = load_gain_bank(DATA_DIR / f"gain_bank_seed{seed}.npz")
        env = SonCompensationEnvV3([val_bank])
        obs, _ = env.reset(seed=seed, options={"cell_idx": seed % NUM_CELLS})
        for _ in range(env.max_steps):
            obs, _, _, truncated, _ = env.step(env.action_space.sample())
        assert truncated and obs.shape == (OBS_DIM_V3,)


# ----------------------------------------------------------------- Phase Q modes
def test_continuous_action_mode_passes_check_env(bank):
    from gymnasium import spaces

    env = SonCompensationEnvV3([bank], action_mode="continuous")
    check_env(env, warn=True)
    assert isinstance(env.action_space, spaces.Box)
    assert env.action_space.shape == (2 * NUM_CELLS,)


def test_v2_observation_mode_passes_check_env(bank):
    from son.envs_v3 import OBS_DIM_V2_COMPAT

    env = SonCompensationEnvV3([bank], obs_mode="v2")
    check_env(env, warn=True)
    assert env.observation_space.shape == (OBS_DIM_V2_COMPAT,)
    obs, _ = env.reset(seed=13, options={"cell_idx": 4})
    assert obs.shape == (OBS_DIM_V2_COMPAT,)
    assert np.isclose(np.sum(obs[:NUM_CELLS]), 1.0)
    # v2 observation: failed-cell power sentinel lives in the third block
    assert obs[NUM_CELLS * 2 + 4] == -1.0


def test_continuous_and_discrete_actions_agree(bank):
    """A continuous action at a discrete grid point must reproduce it exactly."""
    discrete = np.array([2] * NUM_CELLS + [3] * NUM_CELLS)
    continuous = np.concatenate(
        [
            discrete[:NUM_CELLS] / (len(TILT_LEVELS) - 1) * 2.0 - 1.0,
            np.array(
                [
                    (POWER_LEVELS_V3[i] - POWER_MIN_DBM)
                    / (POWER_MAX_DBM - POWER_MIN_DBM)
                    * 2.0
                    - 1.0
                    for i in discrete[NUM_CELLS:]
                ]
            ),
        ]
    ).astype(np.float32)

    env_d = SonCompensationEnvV3([bank])
    env_c = SonCompensationEnvV3([bank], action_mode="continuous")
    env_d.reset(seed=21, options={"cell_idx": 0})
    env_c.reset(seed=21, options={"cell_idx": 0})
    env_d.step(discrete)
    env_c.step(continuous)
    assert np.allclose(env_d.tilts, env_c.tilts)
    assert np.allclose(env_d.powers, env_c.powers)

