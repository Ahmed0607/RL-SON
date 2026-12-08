"""Fault detector v3: non-trivial faults, measurement noise and context features (Phase O).

Fault types (same map, same gain banks, no tower/scene changes):
- ``healthy``
- ``single_cell``: one cell at the failed power (-100 dBm)
- ``site``: all three sectors of one site failed
- ``partial``: one cell's power reduced by 6, 10 or 20 dB
- ``double``: two distinct cells failed

Per-cell labels: ``healthy`` (0), ``failed`` (1), ``partial`` (2),
``degraded_neighbor`` (3). Data are split strictly by UE-layout seed:
train = ``TRAIN_SEEDS_V3`` (21 layouts), validation = ``VAL_SEEDS`` (401-403).
Layouts 201-203 are never touched here; the final test CSV is produced by
``son.evaluate_final`` in Phase R.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
)

from son.baselines import build_outage_scenarios
from son.config import (
    CELL_NAMES,
    DATA_DIR,
    DEFAULT_POWER_DBM,
    DEFAULT_TILT_DEG,
    FAILED_POWER_DBM,
    FIGURES_DIR,
    MODELS_DIR,
    NUM_CELLS,
    SECTORS_PER_SITE,
    SITES,
    TABLES_DIR,
    TRAIN_SEEDS_V3,
    VAL_SEEDS,
    assert_no_test_seeds,
)
from son.gain_bank import load_gain_bank
from son.kpi import compute_kpis, mix_gain_bank

CLASS_NAMES = ("healthy", "failed", "partial", "degraded_neighbor")
CLASS_DISPLAY = ("Healthy", "Failed", "Partial", "Degraded neighbor")
BASE_FEATURES = [
    "connected_ues",
    "rlf_count",
    "rlf_ratio",
    "mean_rsrp_dbm",
    "mean_sinr_db",
    "throughput_mbps",
]
BASELINE_OBS = ["connected_ues", "rlf_ratio", "mean_rsrp_dbm", "mean_sinr_db", "throughput_mbps"]
DELTA_COLS = [f"{col}_delta" for col in BASELINE_OBS]
DELTA_FEATURES = DELTA_COLS + ["connected_ratio", "throughput_ratio"]
CONTEXT_COLS = ["mean_rsrp_dbm", "mean_sinr_db", "throughput_mbps", "connected_ues", "rlf_ratio"]
CONTEXT_FEATURES = [
    f"{col}{suffix}"
    for col in CONTEXT_COLS + DELTA_COLS
    for suffix in ("_minus_median", "_rank")
] + ["load_ratio_site", "site_load_ratio", "site_zero_load_count"]
FEATURES = BASE_FEATURES + DELTA_FEATURES + CONTEXT_FEATURES

PARTIAL_DB_LEVELS = (6.0, 10.0, 20.0)


# --------------------------------------------------------------------- scenarios
def iter_fault_scenarios(
    layout_seed: int,
    rng: np.random.Generator,
    healthy_reps: int = 6,
    single_reps: int = 2,
    site_reps: int = 3,
    partial_reps: int = 2,
    n_double: int = 12,
) -> Iterator[dict[str, Any]]:
    """Yield fault scenarios for one layout (UE positions unchanged)."""
    base = np.full(NUM_CELLS, DEFAULT_POWER_DBM, dtype=np.float32)
    tilts = np.full(NUM_CELLS, DEFAULT_TILT_DEG, dtype=np.float32)
    zero = np.zeros(NUM_CELLS, dtype=bool)

    def make(
        name: str,
        fault_type: str,
        failed: np.ndarray,
        partial: np.ndarray,
        partial_db: np.ndarray | None = None,
    ) -> dict[str, Any]:
        powers = base.copy()
        powers[failed] = FAILED_POWER_DBM
        if partial_db is not None:
            for j in np.where(partial)[0]:
                powers[j] = DEFAULT_POWER_DBM - float(partial_db[j])
        return {
            "scenario_key": f"{layout_seed}:{name}",
            "fault_type": fault_type,
            "failed_mask": failed,
            "partial_mask": partial,
            "powers": powers,
            "tilts": tilts,
        }

    for rep in range(healthy_reps):
        yield make(f"healthy_{rep}", "healthy", zero, zero)

    for c_idx, c_name in enumerate(CELL_NAMES):
        for rep in range(single_reps):
            failed = np.zeros(NUM_CELLS, dtype=bool)
            failed[c_idx] = True
            yield make(f"single_{c_name}_{rep}", "single_cell", failed, zero)

    for s_idx, s_name in enumerate(SITES):
        failed = np.zeros(NUM_CELLS, dtype=bool)
        failed[s_idx * SECTORS_PER_SITE : (s_idx + 1) * SECTORS_PER_SITE] = True
        for rep in range(site_reps):
            yield make(f"site_{s_name}_{rep}", "site", failed, zero)

    for c_idx, c_name in enumerate(CELL_NAMES):
        for db in PARTIAL_DB_LEVELS:
            for rep in range(partial_reps):
                partial = np.zeros(NUM_CELLS, dtype=bool)
                partial_db = np.zeros(NUM_CELLS, dtype=np.float32)
                partial[c_idx] = True
                partial_db[c_idx] = db
                yield make(
                    f"partial_{c_name}_{int(db)}dB_{rep}",
                    "partial",
                    zero,
                    partial,
                    partial_db=partial_db,
                )

    all_pairs = list(itertools.combinations(range(NUM_CELLS), 2))
    if n_double is None or n_double >= len(all_pairs):
        chosen = all_pairs
    else:
        idx = rng.choice(len(all_pairs), size=int(n_double), replace=False)
        chosen = [all_pairs[i] for i in sorted(idx)]
    for pair in chosen:
        failed = np.zeros(NUM_CELLS, dtype=bool)
        failed[list(pair)] = True
        yield make(f"double_{pair[0]}_{pair[1]}", "double", failed, zero)


def _sample_ue_subset(rng: np.random.Generator, n_ues: int) -> np.ndarray:
    frac = float(rng.uniform(0.70, 1.0))
    n_keep = max(int(round(frac * n_ues)), 1)
    return np.sort(rng.choice(n_ues, size=n_keep, replace=False))


def _measure_scenario(
    gain_bank: Mapping[float, np.ndarray],
    scenario: dict[str, Any],
    ue_idx: np.ndarray,
    rng: np.random.Generator,
    noise_db: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (clean KPI for labels, noisy KPI for features)."""
    g_mix = mix_gain_bank(gain_bank, scenario["tilts"])[ue_idx]
    kpi = compute_kpis(g_mix, scenario["tilts"], scenario["powers"])
    noisy = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in kpi.items()}
    if noise_db > 0:
        noisy["cell_mean_rsrp_dbm"] = np.asarray(noisy["cell_mean_rsrp_dbm"], dtype=np.float32) + rng.normal(
            0.0, noise_db, size=NUM_CELLS
        ).astype(np.float32)
        noisy["cell_mean_sinr_db"] = np.asarray(noisy["cell_mean_sinr_db"], dtype=np.float32) + rng.normal(
            0.0, noise_db, size=NUM_CELLS
        ).astype(np.float32)
    return kpi, noisy


def _labels_for_scenario(
    kpi_clean: dict[str, Any],
    scenario: dict[str, Any],
    healthy_sinr: np.ndarray,
) -> np.ndarray:
    statuses = np.zeros(NUM_CELLS, dtype=int)
    statuses[scenario["failed_mask"]] = 1
    # Partial power reduction is a class of its own, and wins over "degraded".
    partial = np.asarray(scenario["partial_mask"], dtype=bool)
    statuses[partial & (statuses == 0)] = 2
    for j in range(NUM_CELLS):
        if statuses[j] != 0 or int(kpi_clean["cell_loads"][j]) == 0:
            continue
        degraded = (
            float(kpi_clean["cell_rlf_ratios"][j]) > 0.05
            or float(kpi_clean["cell_mean_sinr_db"][j]) < float(healthy_sinr[j]) - 1.5
        )
        if degraded:
            statuses[j] = 3
    return statuses


# ------------------------------------------------------------------------ dataset
def build_v3_dataset(
    out_csv: Path = DATA_DIR / "son_dataset_v3.csv",
    force: bool = False,
    train_seeds: Sequence[int] = TRAIN_SEEDS_V3,
    val_seeds: Sequence[int] = VAL_SEEDS,
    noise_db: float = 1.5,
    n_double: int = 12,
) -> pd.DataFrame:
    """Build the labelled, noisy per-cell dataset from clean gain banks."""
    train_seeds = tuple(int(s) for s in train_seeds)
    val_seeds = tuple(int(s) for s in val_seeds)
    assert_no_test_seeds(train_seeds)
    assert_no_test_seeds(val_seeds)

    if out_csv.exists() and not force:
        print(f"Skipping dataset build (exists): {out_csv}")
        return pd.read_csv(out_csv)

    rng = np.random.default_rng(2026)
    rows: list[dict[str, Any]] = []
    for split, seeds in (("train", train_seeds), ("val", val_seeds)):
        for layout_seed in seeds:
            bank, _ = load_gain_bank(DATA_DIR / f"gain_bank_seed{layout_seed}.npz")
            default_powers = np.full(NUM_CELLS, DEFAULT_POWER_DBM, dtype=np.float32)
            healthy_kpi = compute_kpis(
                mix_gain_bank(bank, np.full(NUM_CELLS, DEFAULT_TILT_DEG)), 
                np.full(NUM_CELLS, DEFAULT_TILT_DEG),
                default_powers,
            )
            healthy_sinr = np.asarray(healthy_kpi["cell_mean_sinr_db"], dtype=np.float32)
            baseline_frame = _kpi_to_frame(healthy_kpi)
            n_ues = next(iter(bank.values())).shape[0]

            for scenario in iter_fault_scenarios(layout_seed, rng, n_double=n_double):
                ue_idx = _sample_ue_subset(rng, n_ues)
                kpi_clean, kpi_noisy = _measure_scenario(bank, scenario, ue_idx, rng, noise_db)
                statuses = _labels_for_scenario(kpi_clean, scenario, healthy_sinr)
                for j, tower in enumerate(CELL_NAMES):
                    connected = max(
                        int(kpi_noisy["cell_loads"][j]) - int(kpi_noisy["cell_rlf_counts"][j]), 0
                    )
                    rows.append(
                        {
                            "layout_seed": int(layout_seed),
                            "split": split,
                            "scenario_key": scenario["scenario_key"],
                            "fault_type": scenario["fault_type"],
                            "tower": tower,
                            "connected_ues": connected,
                            "rlf_count": int(kpi_noisy["cell_rlf_counts"][j]),
                            "rlf_ratio": float(kpi_noisy["cell_rlf_ratios"][j]),
                            "mean_rsrp_dbm": float(kpi_noisy["cell_mean_rsrp_dbm"][j]),
                            "mean_sinr_db": float(kpi_noisy["cell_mean_sinr_db"][j]),
                            "throughput_mbps": float(kpi_noisy["cell_throughputs_mbps"][j]),
                            "cell_status": int(statuses[j]),
                            **{
                                f"base_{col}": float(baseline_frame.iloc[j][col])
                                for col in BASELINE_OBS
                            },
                        }
                    )

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, encoding="utf-8")
    print(f"Saved {out_csv} ({len(df)} rows, {df['cell_status'].value_counts().to_dict()})")
    return df


# ----------------------------------------------------------------------- features
def _tower_baseline(train_df: pd.DataFrame) -> pd.DataFrame:
    """Global per-tower fallback baseline (used only if no layout baseline is given)."""
    healthy = train_df[train_df["cell_status"] == 0]
    return healthy.groupby("tower")[BASELINE_OBS].mean()


def _site_index(tower: str) -> int:
    return CELL_NAMES.index(tower) // SECTORS_PER_SITE


def attach_baseline(df: pd.DataFrame, baseline: pd.DataFrame) -> pd.DataFrame:
    """Attach ``base_*`` columns by mapping each tower to its healthy baseline."""
    base = baseline.set_index("tower") if "tower" in baseline.columns else baseline
    out = df.copy()
    for col in BASELINE_OBS:
        out[f"base_{col}"] = out["tower"].map(base[col]).astype(float)
    return out


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Attach baseline deltas/ratios and network-context features (Phase O item 3)."""
    out = df.copy()
    for col in BASELINE_OBS:
        out[f"{col}_delta"] = out[col] - out[f"base_{col}"]
    out["connected_ratio"] = (out["connected_ues"] + 1.0) / (out["base_connected_ues"] + 1.0)
    out["throughput_ratio"] = out["throughput_mbps"] / (out["base_throughput_mbps"] + 1.0)

    if "scenario_key" not in out.columns:
        out["scenario_key"] = "predict"
    grouped = out.groupby("scenario_key", sort=False)
    for col in CONTEXT_COLS + DELTA_COLS:
        out[f"{col}_minus_median"] = out[col] - grouped[col].transform("median")
        out[f"{col}_rank"] = grouped[col].rank(pct=True)

    out["_site"] = out["tower"].map(_site_index)
    site_group = out.groupby(["scenario_key", "_site"])
    site_load = site_group["connected_ues"].transform("sum")
    site_base_load = site_group["base_connected_ues"].transform("sum")
    out["load_ratio_site"] = np.where(site_load > 0, out["connected_ues"] / site_load, 0.0)
    out["site_load_ratio"] = np.where(
        site_base_load > 0, site_load / np.maximum(site_base_load, 1e-6), 0.0
    )
    zero_like = ((out["connected_ues"] == 0) & (out["base_connected_ues"] >= 2)).astype(float)
    out["site_zero_load_count"] = zero_like.groupby(
        [out["scenario_key"], out["_site"]]
    ).transform("sum")
    return out.drop(columns=["_site"])


def make_model_zoo() -> dict[str, Any]:
    return {
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=16,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=300,
            max_depth=16,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.08,
            max_leaf_nodes=31,
            class_weight="balanced",
            random_state=42,
        ),
    }


def train_detector_v3(
    dataset_csv: Path = DATA_DIR / "son_dataset_v3.csv",
    out_model: Path = MODELS_DIR / "fault_detector_v3.pkl",
    out_report: Path = TABLES_DIR / "detector_v3_val.csv",
    force: bool = False,
) -> dict[str, Any]:
    """Train RF / ExtraTrees / HistGB, pick by validation macro-F1, save the bundle."""
    if out_model.exists() and not force:
        print(f"Skipping detector v3 training (exists): {out_model}")
        return joblib.load(out_model)

    df = build_v3_dataset(out_csv=dataset_csv, force=force)
    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    assert_no_test_seeds(train_df["layout_seed"].unique())
    assert_no_test_seeds(val_df["layout_seed"].unique())

    baseline = _tower_baseline(train_df)
    X_train = add_features(train_df)[FEATURES]
    y_train = train_df["cell_status"].astype(int).to_numpy()
    X_val = add_features(val_df)[FEATURES]
    y_val = val_df["cell_status"].astype(int).to_numpy()

    rows = []
    best_name, best_model, best_f1, best_pred = None, None, -1.0, None
    for name, model in make_model_zoo().items():
        model.fit(X_train, y_train)
        pred = model.predict(X_val).astype(int)
        macro_f1 = float(f1_score(y_val, pred, average="macro"))
        acc = float(accuracy_score(y_val, pred))
        report = classification_report(
            y_val,
            pred,
            labels=list(range(len(CLASS_NAMES))),
            target_names=list(CLASS_NAMES),
            output_dict=True,
            zero_division=0,
        )
        for class_name in CLASS_NAMES:
            row = {
                "model": name,
                "class": class_name,
                "precision": round(float(report[class_name]["precision"]), 4),
                "recall": round(float(report[class_name]["recall"]), 4),
                "f1": round(float(report[class_name]["f1-score"]), 4),
                "support": int(report[class_name]["support"]),
            }
            rows.append(row)
        rows.append(
            {
                "model": name,
                "class": "macro_avg",
                "precision": round(float(report["macro avg"]["precision"]), 4),
                "recall": round(float(report["macro avg"]["recall"]), 4),
                "f1": round(macro_f1, 4),
                "support": int(len(y_val)),
            }
        )
        rows.append(
            {
                "model": name,
                "class": "accuracy",
                "precision": round(acc, 4),
                "recall": round(acc, 4),
                "f1": round(acc, 4),
                "support": int(len(y_val)),
            }
        )
        print(f"[detector_v3] {name}: val macro-F1={macro_f1:.4f} accuracy={acc:.4f}")
        if macro_f1 > best_f1:
            best_name, best_model, best_f1, best_pred = name, model, macro_f1, pred

    report_df = pd.DataFrame(rows)
    out_report.parent.mkdir(parents=True, exist_ok=True)
    report_df.to_csv(out_report, index=False, encoding="utf-8")
    out_report.with_suffix(".md").write_text(report_df.to_markdown(index=False) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    ConfusionMatrixDisplay.from_predictions(
        y_val,
        best_pred,
        labels=list(range(len(CLASS_NAMES))),
        display_labels=list(CLASS_DISPLAY),
        cmap="Greens",
        ax=ax,
        normalize="true",
    )
    ax.set_title(
        f"Fault Detector v3 ({best_name}, val macro-F1={best_f1:.3f})", fontweight="bold"
    )
    plt.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    cm_png = FIGURES_DIR / "detector_v3_confusion_matrix.png"
    fig.savefig(cm_png, dpi=200)
    plt.close(fig)

    bundle = {
        "model": best_model,
        "model_name": best_name,
        "baseline": baseline,
        "features": list(FEATURES),
        "class_names": list(CLASS_NAMES),
        "val_macro_f1": best_f1,
        "labels": list(range(len(CLASS_NAMES))),
    }
    out_model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_model)
    print(
        f"Saved {out_model} (best={best_name}, val macro-F1={best_f1:.4f}); report {out_report}"
    )
    return bundle


# ---------------------------------------------------------------------- inference
def _kpi_to_frame(kpi: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for j, tower in enumerate(CELL_NAMES):
        connected = max(int(kpi["cell_loads"][j]) - int(kpi["cell_rlf_counts"][j]), 0)
        rows.append(
            {
                "tower": tower,
                "connected_ues": connected,
                "rlf_count": int(kpi["cell_rlf_counts"][j]),
                "rlf_ratio": float(kpi["cell_rlf_ratios"][j]),
                "mean_rsrp_dbm": float(kpi["cell_mean_rsrp_dbm"][j]),
                "mean_sinr_db": float(kpi["cell_mean_sinr_db"][j]),
                "throughput_mbps": float(kpi["cell_throughputs_mbps"][j]),
            }
        )
    return pd.DataFrame(rows)


def control_mask_v3(statuses: np.ndarray) -> np.ndarray:
    """Cells the controller must not command: failed or partially degraded.

    A partial cell still serves traffic at reduced power; commanding it as if
    it were healthy would tilt/power it up on top of a fault, so the safe
    control mask covers both classes. The physical power of a failed cell is
    anyway forced down by the environment.
    """
    return np.isin(np.asarray(statuses, dtype=int), (1, 2))


def predict_statuses_v3(
    bundle: dict[str, Any],
    kpi: dict[str, Any],
    baseline_kpi: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (4-class statuses, failed mask) for a measured KPI snapshot.

    ``baseline_kpi`` is the cell's normal-operation KPI snapshot for the same
    layout (standard SON prior). If omitted, the global train baseline stored
    in the bundle is used.
    """
    df = _kpi_to_frame(kpi)
    baseline = _kpi_to_frame(baseline_kpi) if baseline_kpi is not None else bundle["baseline"]
    df = attach_baseline(df, baseline)
    X = add_features(df)[bundle["features"]]
    statuses = np.asarray(bundle["model"].predict(X), dtype=int)
    return statuses, statuses == 1


# --------------------------------------------------------------------- evaluation
def evaluate_mask_match_v3(
    bundle: dict[str, Any],
    val_seeds: Sequence[int] = VAL_SEEDS,
    noise_levels: Sequence[float] = (0.0, 1.5, 3.0),
    out_csv: Path = TABLES_DIR / "detector_v3_mask_match_val.csv",
    force: bool = False,
) -> pd.DataFrame:
    """Exact mask match per fault type and measurement-noise level.

    ``mask_exact`` compares the predicted *failed* mask with the true failed
    cells (the detector's diagnostic output). ``control_exact`` compares the
    safe control mask (failed or partial, see ``control_mask_v3``) with the
    truly impaired cells, which is what the closed loop actually consumes.
    """
    if out_csv.exists() and not force:
        print(f"Skipping mask-match evaluation (exists): {out_csv}")
        return pd.read_csv(out_csv)

    rows = []
    for noise_db in noise_levels:
        for layout_seed in val_seeds:
            bank, _ = load_gain_bank(DATA_DIR / f"gain_bank_seed{layout_seed}.npz")
            tilts = np.full(NUM_CELLS, DEFAULT_TILT_DEG, dtype=np.float32)
            healthy_kpi = compute_kpis(
                mix_gain_bank(bank, tilts), tilts, np.full(NUM_CELLS, DEFAULT_POWER_DBM)
            )
            rng = np.random.default_rng(7000 + int(noise_db * 10) + int(layout_seed))
            for scenario in iter_fault_scenarios(layout_seed, rng, n_double=None):
                ue_idx = _sample_ue_subset(rng, next(iter(bank.values())).shape[0])
                _, kpi_noisy = _measure_scenario(bank, scenario, ue_idx, rng, noise_db)
                statuses, pred_mask = predict_statuses_v3(bundle, kpi_noisy, baseline_kpi=healthy_kpi)
                true_mask = scenario["failed_mask"]
                true_impaired = true_mask | scenario["partial_mask"]
                rows.append(
                    {
                        "layout_seed": int(layout_seed),
                        "noise_db": float(noise_db),
                        "fault_type": scenario["fault_type"],
                        "scenario_key": scenario["scenario_key"],
                        "mask_exact": int(np.array_equal(pred_mask, true_mask)),
                        "control_exact": int(
                            np.array_equal(control_mask_v3(statuses), true_impaired)
                        ),
                        "false_alarms": int(np.sum(pred_mask & ~true_mask)),
                        "missed_cells": int(np.sum(~pred_mask & true_mask)),
                    }
                )
    raw = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(out_csv, index=False, encoding="utf-8")

    summary = (
        raw.groupby(["noise_db", "fault_type"], as_index=False)
        .agg(
            n_scenarios=("mask_exact", "size"),
            mask_exact_pct=("mask_exact", lambda s: round(float(s.mean()) * 100.0, 2)),
            control_exact_pct=("control_exact", lambda s: round(float(s.mean()) * 100.0, 2)),
            false_alarms=("false_alarms", "sum"),
            missed_cells=("missed_cells", "sum"),
        )
        .sort_values(["noise_db", "fault_type"])
    )
    md_path = out_csv.with_name("detector_v3_mask_match_val.md")
    md_path.write_text(summary.to_markdown(index=False) + "\n", encoding="utf-8")
    print(summary.to_markdown(index=False))
    return raw


def print_class_difficulty(bundle: dict[str, Any], val_seeds: Sequence[int] = VAL_SEEDS) -> None:
    """Small helper used by the docs: most confused classes on validation."""
    df = build_v3_dataset()
    val = df[df["split"] == "val"]
    X = add_features(val)[bundle["features"]]
    y = val["cell_status"].astype(int).to_numpy()
    pred = np.asarray(bundle["model"].predict(X), dtype=int)
    report = classification_report(
        y, pred, labels=list(range(len(CLASS_NAMES))), target_names=list(CLASS_NAMES), zero_division=0
    )
    print(report)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train fault detector v3 (Phase O).")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    bundle = train_detector_v3(force=args.force)
    evaluate_mask_match_v3(bundle, force=args.force)
    print_class_difficulty(bundle)


if __name__ == "__main__":
    main()
