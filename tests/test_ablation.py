"""Tests for the Phase Q ablation design (no training)."""

import numpy as np
import pandas as pd
import pytest

from son.ablation import (
    ablation_arms,
    paired_best_of_5,
    plot_ablation,
    summarize_ablation,
    validate_arms,
)
from son.config import GAIN_BANK_TEST_SEEDS, TRAIN_SEEDS_V3


def test_arm_ids_are_unique():
    ids = [a.arm_id for a in ablation_arms()]
    assert len(ids) == len(set(ids))
    assert ids[0] == "reference"


def test_each_arm_changes_exactly_one_factor():
    ref = ablation_arms()[0]
    for arm in ablation_arms()[1:]:
        changed = [
            arm.action_mode != ref.action_mode,
            arm.obs_mode != ref.obs_mode,
            arm.reward != ref.reward,
            arm.train_seeds != ref.train_seeds,
        ]
        assert sum(changed) == 1, f"{arm.arm_id} changes {sum(changed)} factors"


def test_layout_arm_sizes():
    by_id = {a.arm_id: a for a in ablation_arms()}
    assert len(by_id["layouts_1"].train_seeds) == 1
    assert len(by_id["layouts_5"].train_seeds) == 5
    assert len(by_id["reference"].train_seeds) == 21


def test_ablation_never_uses_test_layouts():
    validate_arms()
    for arm in ablation_arms():
        assert not (set(arm.train_seeds) & set(GAIN_BANK_TEST_SEEDS))
        assert set(arm.train_seeds) <= set(TRAIN_SEEDS_V3)


def _synthetic_raw() -> pd.DataFrame:
    rows = []
    for arm, factor, setting in (
        ("reference", "reference", "discrete"),
        ("reward_a", "reward", "a"),
    ):
        for seed in (42, 101):
            for method, base in (("last", 20.0), ("best5", 18.0)):
                for outage in ("cell", "site"):
                    for layout in (401, 402):
                        rows.append(
                            {
                                "arm_id": arm,
                                "factor": factor,
                                "setting": setting,
                                "agent_seed": seed,
                                "method": method,
                                "outage_type": outage,
                                "qos_outage_pct": base + (0.1 if seed == 101 else -0.1),
                                "mean_sinr_db": 10.0,
                                "p05_sinr_db": 0.5,
                                "throughput_mbps": 290.0,
                                "layout_seed": layout,
                            }
                        )
    return pd.DataFrame(rows)


def test_summarize_ablation_mean_std():
    summary = summarize_ablation(_synthetic_raw())
    ref = summary[(summary["arm"] == "reference") & (summary["method"] == "last")]
    assert len(ref) == 2  # cell + site
    assert np.allclose(ref["qos_outage_pct_mean"], 20.0)
    assert np.allclose(ref["qos_outage_pct_std"], 0.141, atol=1e-3)


def test_paired_best_of_5_delta():
    paired = paired_best_of_5(summarize_ablation(_synthetic_raw()))
    assert np.allclose(paired["best_minus_last_pp"], -2.0)
    assert {"arm", "outage_type", "last", "best5", "best_minus_last_pp"} <= set(paired.columns)


def test_plot_ablation_writes_png(tmp_path):
    out = tmp_path / "ablation.png"
    plot_ablation(summarize_ablation(_synthetic_raw()), out)
    assert out.exists() and out.stat().st_size > 1000
