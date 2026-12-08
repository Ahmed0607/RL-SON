"""Tests for the Phase R final-evaluation guards and statistics (no test data)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from son.evaluate_final import (
    _bootstrap_mean_ci,
    guard_outputs,
    output_paths,
    paired_bootstrap_ci,
    validate_dry_run_layouts,
    validate_test_layouts,
)


def test_output_paths_unique():
    paths = output_paths()
    assert len(paths) == len(set(paths))
    assert any(p.name == "final_manifest.json" for p in paths)


def test_guard_refuses_existing_outputs(tmp_path):
    existing = tmp_path / "final_comparison.csv"
    existing.write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError):
        guard_outputs([existing], force=False, force_reason=None)


def test_guard_force_requires_reason(tmp_path):
    with pytest.raises(ValueError):
        guard_outputs([tmp_path / "missing.csv"], force=True, force_reason=None)
    with pytest.raises(ValueError):
        guard_outputs([tmp_path / "missing.csv"], force=True, force_reason="   ")
    # A documented reason lets a deliberate rerun proceed.
    guard_outputs([tmp_path / "missing.csv"], force=True, force_reason="fixed parser bug")


def test_validate_test_layouts_is_exact():
    assert validate_test_layouts((201, 202, 203)) == (201, 202, 203)
    with pytest.raises(ValueError):
        validate_test_layouts((401, 402, 403))
    with pytest.raises(ValueError):
        validate_test_layouts((201, 202))


def test_dry_run_layouts_refuse_test_seeds():
    assert validate_dry_run_layouts((401, 402, 403)) == (401, 402, 403)
    with pytest.raises(ValueError):
        validate_dry_run_layouts((201,))
    with pytest.raises(ValueError):
        validate_dry_run_layouts((401, 201))


def test_bootstrap_ci_contains_mean():
    values = np.linspace(-2.0, 2.0, 36)
    mean, low, high = _bootstrap_mean_ci(values, n_boot=2000)
    assert low <= mean <= high
    assert abs(mean - float(values.mean())) < 1e-9


def _synthetic_frames():
    rows = []
    baseline_rows = []
    hybrid_rows = []
    for layout in (201, 202):
        for scenario in ("Site0", "Site0_Sec1"):
            outage = "cell" if scenario.endswith("Sec1") else "site"
            baseline_rows.append(
                {
                    "layout_seed": layout,
                    "outage_type": outage,
                    "scenario": scenario,
                    "method": "random_search_2000",
                    "qos_outage_pct": 20.0,
                }
            )
            baseline_rows.append(
                {
                    "layout_seed": layout,
                    "outage_type": outage,
                    "scenario": scenario,
                    "method": "simulated_annealing_2000",
                    "qos_outage_pct": 18.0,
                }
            )
            for seed in (1, 2):
                rows.append(
                    {
                        "layout_seed": layout,
                        "outage_type": outage,
                        "scenario": scenario,
                        "method": "ppo_v3_best5",
                        "agent_seed": seed,
                        "qos_outage_pct": 19.0,
                    }
                )
                hybrid_rows.append(
                    {
                        "layout_seed": layout,
                        "outage_type": outage,
                        "scenario": scenario,
                        "method": "hybrid_ppo_v3_sa",
                        "agent_seed": seed,
                        "budget": 206,
                        "qos_outage_pct": 17.0,
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(hybrid_rows), pd.DataFrame(baseline_rows)


def test_paired_bootstrap_signs():
    ppo, hybrid, baseline = _synthetic_frames()
    out = paired_bootstrap_ci(ppo, hybrid, baseline, n_boot=500)
    best_vs_random = out[
        (out["method"] == "ppo_v3_best5")
        & (out["comparator"] == "random_search_2000")
        & (out["outage_type"] == "all")
    ].iloc[0]
    assert abs(best_vs_random["mean_diff_pp"] - (-1.0)) < 1e-9
    hybrid_vs_sa = out[
        (out["method"] == "hybrid_ppo_v3_sa@206")
        & (out["comparator"] == "simulated_annealing_2000")
        & (out["outage_type"] == "all")
    ].iloc[0]
    assert abs(hybrid_vs_sa["mean_diff_pp"] - (-1.0)) < 1e-9
    assert {"ci95_low_pp", "ci95_high_pp", "n_units", "significant"} <= set(out.columns)
