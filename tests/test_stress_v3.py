"""Phase P tests: stress helpers (no training, no model loading)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from son.baselines import eval_no_action
from son.config import DATA_DIR, NUM_CELLS, VAL_SEEDS, assert_no_test_seeds
from son.gain_bank import load_gain_bank
from son.stress_v3 import _baseline_kpi, _summarize, _ue_subset


def test_ue_subset_is_deterministic_and_sized():
    idx1 = _ue_subset(401, 0.5)
    idx2 = _ue_subset(401, 0.5)
    np.testing.assert_array_equal(idx1, idx2)
    assert len(idx1) == len(np.unique(idx1))
    assert 40 <= len(idx1) <= 50
    idx75 = _ue_subset(401, 0.75)
    assert len(idx75) > len(idx1)


def test_baseline_no_action_matches_baselines_module():
    bank, _ = load_gain_bank(DATA_DIR / "gain_bank_seed401.npz")
    mask = np.zeros(NUM_CELLS, dtype=bool)
    mask[0] = True
    ours = _baseline_kpi(bank, mask, "no_action")
    ref = eval_no_action(bank, mask)
    for key in ("qos_outage_pct", "mean_sinr_db", "throughput_mbps"):
        assert abs(ours[key] - ref[key]) < 1e-6


def test_summary_adds_delta_and_gain():
    rows = []
    for method, qos in (
        ("ppo_v3_best5", 20.0),
        ("no_action", 40.0),
        ("max_power", 38.0),
    ):
        for stress, setting in (("in_distribution", "default"), ("ue_density", "50pct")):
            rows.append(
                {
                    "stress": stress,
                    "setting": setting,
                    "outage_type": "cell",
                    "method": method,
                    "qos_outage_pct": qos if stress == "in_distribution" else qos + 1.0,
                    "mean_sinr_db": 10.0,
                    "p05_sinr_db": 0.0,
                    "throughput_mbps": 250.0,
                }
            )
    summary = _summarize(pd.DataFrame(rows))
    ppo = summary[
        (summary["stress"] == "ue_density") & (summary["method"] == "ppo_v3_best5")
    ].iloc[0]
    assert ppo["qos_delta_vs_in_distribution"] == 1.0
    assert ppo["qos_gain_vs_no_action"] == 20.0
    assert ppo["n"] == 1


def test_stress_split_guard_rejects_test_layouts():
    assert_no_test_seeds(VAL_SEEDS)
    try:
        assert_no_test_seeds((201,))
    except ValueError:
        return
    raise AssertionError("test layout 201 must be rejected by the split guard")
