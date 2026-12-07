"""Unit tests for son.kpi reproducing v1 reference numbers from AGENTS.md Section 3."""

import numpy as np
import pytest

from son.config import (
    CELL_NAMES,
    CLEAN_GAIN_BANK_PATH,
    DEFAULT_POWER_DBM,
    DEFAULT_TILT_DEG,
    FAILED_POWER_DBM,
    NUM_CELLS,
    POWER_MAX_DBM,
    SITES,
    TILT_LEVELS,
    V1_PPO_PATH,
)
from son.gain_bank import load_gain_bank
from son.kpi import compute_kpis, mix_gain_bank


def _site_failed_mask(site_name: str) -> np.ndarray:
    return np.array([name.startswith(f"{site_name}_") for name in CELL_NAMES], dtype=bool)


def test_gain_bank_clean_loads_and_validates():
    gain_bank, outdoor_idx = load_gain_bank(CLEAN_GAIN_BANK_PATH)
    assert set(gain_bank.keys()) == {float(t) for t in TILT_LEVELS}
    assert outdoor_idx is not None
    assert len(outdoor_idx) == 86
    for arr in gain_bank.values():
        assert arr.shape == (86, NUM_CELLS)


@pytest.mark.parametrize(
    "site_name, expected_no_action, expected_max_power",
    [
        ("Site0", 29.1, 26.7),
        ("Site1", 27.9, 26.7),
        ("Site2", 40.7, 38.4),
    ],
)
def test_v1_baselines_match_reference(site_name, expected_no_action, expected_max_power):
    gain_bank, _ = load_gain_bank(CLEAN_GAIN_BANK_PATH)
    failed = _site_failed_mask(site_name)

    tilts = np.full(NUM_CELLS, DEFAULT_TILT_DEG, dtype=np.float32)
    powers_no_action = np.full(NUM_CELLS, DEFAULT_POWER_DBM, dtype=np.float32)
    powers_no_action[failed] = FAILED_POWER_DBM

    g_mix = mix_gain_bank(gain_bank, tilts)
    kpi_no_action = compute_kpis(g_mix, tilts, powers_no_action)
    assert abs(kpi_no_action["qos_outage_pct"] - expected_no_action) <= 0.1

    powers_max = np.full(NUM_CELLS, POWER_MAX_DBM, dtype=np.float32)
    powers_max[failed] = FAILED_POWER_DBM
    kpi_max = compute_kpis(g_mix, tilts, powers_max)
    assert abs(kpi_max["qos_outage_pct"] - expected_max_power) <= 0.1


@pytest.mark.parametrize(
    "site_id, site_name, expected_ppo_qos",
    [
        (0, "Site0", 14.0),
        (1, "Site1", 15.1),
        (2, "Site2", 23.3),
    ],
)
def test_v1_ppo_matches_reference(site_id, site_name, expected_ppo_qos):
    from stable_baselines3 import PPO

    gain_bank, _ = load_gain_bank(CLEAN_GAIN_BANK_PATH)
    model = PPO.load(V1_PPO_PATH, device="cpu")
    tilt_levels = np.array(TILT_LEVELS, dtype=np.float32)

    tilts = np.full(NUM_CELLS, DEFAULT_TILT_DEG, dtype=np.float32)
    powers = np.full(NUM_CELLS, DEFAULT_POWER_DBM, dtype=np.float32)
    failed = _site_failed_mask(site_name)
    powers[failed] = FAILED_POWER_DBM

    kpi = compute_kpis(mix_gain_bank(gain_bank, tilts), tilts, powers)
    for _ in range(5):
        obs = np.concatenate([
            np.array([float(site_id)], dtype=np.float32),
            tilts,
            powers,
            kpi["cell_rlf_ratios"],
        ])
        act, _ = model.predict(obs, deterministic=True)
        act = np.clip(act, -1.0, 1.0)
        t_idx = np.round((act[:NUM_CELLS] + 1.0) / 2.0 * (len(tilt_levels) - 1)).astype(int)
        tilts = tilt_levels[t_idx]
        powers = 34.0 + (act[NUM_CELLS:] + 1.0) / 2.0 * 14.0
        powers[failed] = FAILED_POWER_DBM
        kpi = compute_kpis(mix_gain_bank(gain_bank, tilts), tilts, powers)

    assert abs(kpi["qos_outage_pct"] - expected_ppo_qos) <= 0.1
    if site_name == "Site2":
        assert abs(kpi["throughput_mbps"] - 158.4) <= 0.2
