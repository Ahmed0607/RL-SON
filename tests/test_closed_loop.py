"""Smoke tests for Fault Detector v2 and end-to-end closed loop."""

import joblib
import numpy as np
from stable_baselines3 import PPO

from son.closed_loop import run_closed_loop_episode
from son.config import DATA_DIR, MODELS_DIR, NUM_CELLS
from son.gain_bank import load_gain_bank


def test_closed_loop_end_to_end_smoke():
    bank, _ = load_gain_bank(DATA_DIR / "gain_bank_seed201.npz")
    detector = joblib.load(MODELS_DIR / "fault_detector_v2.pkl")
    ppo = PPO.load(MODELS_DIR / "ppo_v2_seed42.zip", device="cpu")

    mask = np.zeros(NUM_CELLS, dtype=bool)
    mask[1] = True  # Site0_Sec1
    res = run_closed_loop_episode(bank, mask, detector, ppo)

    assert res["mask_exact_match"] is True
    assert res["kpi_after"]["qos_outage_pct"] < res["kpi_before"]["qos_outage_pct"]
