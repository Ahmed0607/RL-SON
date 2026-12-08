"""Phase O tests: fault scenarios, context features and control-mask logic.

These tests never touch layouts 201-203 and never train the full detector
(that is done by ``python -m son.detector_v3``); they use one small layout.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from son.config import (
    CELL_NAMES,
    DATA_DIR,
    DEFAULT_POWER_DBM,
    DEFAULT_TILT_DEG,
    FAILED_POWER_DBM,
    NUM_CELLS,
)
from son.detector_v3 import (
    FEATURES,
    PARTIAL_DB_LEVELS,
    _kpi_to_frame,
    _measure_scenario,
    _sample_ue_subset,
    add_features,
    attach_baseline,
    build_v3_dataset,
    control_mask_v3,
    iter_fault_scenarios,
    predict_statuses_v3,
)
from son.gain_bank import load_gain_bank
from son.kpi import compute_kpis, mix_gain_bank


@pytest.fixture(scope="module")
def tiny_dataset(tmp_path_factory) -> pd.DataFrame:
    out = tmp_path_factory.mktemp("detector_v3") / "tiny.csv"
    return build_v3_dataset(out_csv=out, force=True, train_seeds=(42,), val_seeds=())


def test_scenarios_cover_all_fault_types_and_power_levels():
    rng = np.random.default_rng(0)
    scenarios = list(iter_fault_scenarios(42, rng, n_double=5))
    types = {s["fault_type"] for s in scenarios}
    assert types == {"healthy", "single_cell", "site", "partial", "double"}

    partial = [s for s in scenarios if s["fault_type"] == "partial"]
    levels = {round(DEFAULT_POWER_DBM - float(s["powers"][s["partial_mask"]][0]), 1) for s in partial}
    assert levels == set(PARTIAL_DB_LEVELS)

    for scenario in scenarios:
        if scenario["fault_type"] in {"single_cell", "site", "double"}:
            assert np.all(scenario["powers"][scenario["failed_mask"]] == FAILED_POWER_DBM)
        assert not np.any(scenario["failed_mask"] & scenario["partial_mask"])


def test_ue_subset_is_70_to_100_percent():
    rng = np.random.default_rng(1)
    for _ in range(20):
        idx = _sample_ue_subset(rng, 100)
        assert 70 <= len(idx) <= 100
        assert len(np.unique(idx)) == len(idx)


def test_features_are_finite_and_complete(tiny_dataset: pd.DataFrame):
    frame = add_features(tiny_dataset)
    assert set(FEATURES) <= set(frame.columns)
    values = frame[FEATURES].to_numpy(dtype=float)
    assert np.isfinite(values).all()
    assert len(FEATURES) == len(set(FEATURES))


def test_labels_agree_with_scenario_masks(tiny_dataset: pd.DataFrame):
    # Failed cells are labelled 1; partial cells are labelled 2.
    failed = tiny_dataset[tiny_dataset["fault_type"] == "single_cell"]
    assert (failed["cell_status"] == 1).any()
    partial = tiny_dataset[tiny_dataset["fault_type"] == "partial"]
    assert (partial["cell_status"] == 2).any()
    healthy = tiny_dataset[tiny_dataset["fault_type"] == "healthy"]
    assert set(healthy["cell_status"].unique()) <= {0, 3}


def test_control_mask_includes_failed_and_partial():
    statuses = np.array([0, 0, 3, 2, 1, 0, 0, 0, 0])
    mask = control_mask_v3(statuses)
    assert mask.tolist() == [False, False, False, True, True, False, False, False, False]


def test_detector_bundle_predicts_shape_and_mask(tiny_dataset: pd.DataFrame):
    frame = add_features(tiny_dataset)
    model = HistGradientBoostingClassifier(max_iter=30, random_state=0).fit(
        frame[FEATURES], frame["cell_status"].astype(int)
    )
    bundle = {
        "model": model,
        "features": list(FEATURES),
        "baseline": pd.DataFrame({"tower": CELL_NAMES}),
    }

    bank, _ = load_gain_bank(DATA_DIR / "gain_bank_seed42.npz")
    tilts = np.full(NUM_CELLS, DEFAULT_TILT_DEG)
    healthy = compute_kpis(mix_gain_bank(bank, tilts), tilts, np.full(NUM_CELLS, DEFAULT_POWER_DBM))
    powers = np.full(NUM_CELLS, DEFAULT_POWER_DBM)
    powers[2] = FAILED_POWER_DBM
    measured = compute_kpis(mix_gain_bank(bank, tilts), tilts, powers)

    statuses, mask = predict_statuses_v3(
        bundle, measured, baseline_kpi=healthy
    )
    assert statuses.shape == (NUM_CELLS,) and mask.shape == (NUM_CELLS,)
    assert mask.dtype == bool
    np.testing.assert_array_equal(mask, statuses == 1)


def test_baseline_columns_are_attached_by_tower(tiny_dataset: pd.DataFrame):
    frame = _kpi_to_frame(
        compute_kpis(
            mix_gain_bank(load_gain_bank(DATA_DIR / "gain_bank_seed42.npz")[0], np.full(NUM_CELLS, DEFAULT_TILT_DEG)),
            np.full(NUM_CELLS, DEFAULT_TILT_DEG),
            np.full(NUM_CELLS, DEFAULT_POWER_DBM),
        )
    )
    attached = attach_baseline(frame, frame.set_index("tower"))
    assert len(attached) == NUM_CELLS
    for col in ("base_connected_ues", "base_mean_sinr_db"):
        assert attached[col].notna().all()
