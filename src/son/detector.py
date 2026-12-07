"""Fault detector v2: dataset generation on clean gain banks, RF training, and inference."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score

from son.config import (
    CELL_NAMES,
    DATA_DIR,
    DEFAULT_POWER_DBM,
    DEFAULT_TILT_DEG,
    FAILED_POWER_DBM,
    FIGURES_DIR,
    GAIN_BANK_TEST_SEEDS,
    GAIN_BANK_TRAIN_SEEDS,
    MODELS_DIR,
    NUM_CELLS,
    SECTORS_PER_SITE,
    SITES,
    TABLES_DIR,
)
from son.gain_bank import load_gain_bank
from son.kpi import compute_kpis, mix_gain_bank

KPI_FEATURES = [
    "connected_ues",
    "rlf_count",
    "rlf_ratio",
    "mean_rsrp_dbm",
    "mean_sinr_db",
    "throughput_mbps",
]


def _kpi_to_cell_rows(
    kpi: dict[str, Any],
    layout_seed: int,
    split: str,
    scenario_id: str,
    statuses: np.ndarray,
) -> list[dict[str, Any]]:
    rows = []
    for j, name in enumerate(CELL_NAMES):
        connected = int(kpi["cell_loads"][j]) - int(kpi["cell_rlf_counts"][j])
        rows.append({
            "layout_seed": int(layout_seed),
            "split": split,
            "scenario_id": scenario_id,
            "tower": name,
            "connected_ues": max(connected, 0),
            "rlf_count": int(kpi["cell_rlf_counts"][j]),
            "rlf_ratio": float(kpi["cell_rlf_ratios"][j]),
            "mean_rsrp_dbm": float(kpi["cell_mean_rsrp_dbm"][j]),
            "mean_sinr_db": float(kpi["cell_mean_sinr_db"][j]),
            "throughput_mbps": float(kpi["cell_throughputs_mbps"][j]),
            "cell_status": int(statuses[j]),
        })
    return rows


def build_v2_dataset(
    out_csv: Path = DATA_DIR / "son_dataset_v2.csv",
    force: bool = False,
) -> pd.DataFrame:
    """Generate clean-bank fault dataset across train (42,101-104) and test (201-203) seeds."""
    if out_csv.exists() and not force:
        print(f"Skipping dataset build (exists): {out_csv}")
        return pd.read_csv(out_csv)

    rng = np.random.default_rng(42)
    rows: list[dict[str, Any]] = []
    all_seeds = [(s, "train") for s in GAIN_BANK_TRAIN_SEEDS] + [(s, "test") for s in GAIN_BANK_TEST_SEEDS]

    for seed, split in all_seeds:
        bank, _ = load_gain_bank(DATA_DIR / f"gain_bank_seed{seed}.npz")
        tilts = np.full(NUM_CELLS, DEFAULT_TILT_DEG, dtype=np.float32)
        g_mix = mix_gain_bank(bank, tilts)

        base_powers = np.full(NUM_CELLS, DEFAULT_POWER_DBM, dtype=np.float32)
        healthy_kpi = compute_kpis(g_mix, tilts, base_powers)
        healthy_sinr = healthy_kpi["cell_mean_sinr_db"]

        # 1. Healthy snapshots (10 per layout)
        for rep in range(10):
            p = base_powers + rng.normal(0.0, 0.5, size=NUM_CELLS).astype(np.float32)
            kpi = compute_kpis(g_mix, tilts, p)
            rows.extend(_kpi_to_cell_rows(kpi, seed, split, f"healthy_{rep}", np.zeros(NUM_CELLS, dtype=int)))

        # 2. Single-sector outages (9 cells x 2 reps per layout)
        for c_idx, c_name in enumerate(CELL_NAMES):
            for rep in range(2):
                p = base_powers + rng.normal(0.0, 0.5, size=NUM_CELLS).astype(np.float32)
                p[c_idx] = FAILED_POWER_DBM
                kpi = compute_kpis(g_mix, tilts, p)
                statuses = np.zeros(NUM_CELLS, dtype=int)
                for j in range(NUM_CELLS):
                    if j == c_idx:
                        statuses[j] = 1
                    elif kpi["cell_rlf_ratios"][j] > 0.05 or kpi["cell_mean_sinr_db"][j] < healthy_sinr[j] - 1.5:
                        statuses[j] = 2
                rows.extend(_kpi_to_cell_rows(kpi, seed, split, f"cell_{c_name}_{rep}", statuses))

        # 3. Full-site outages (3 sites x 4 reps per layout)
        for s_idx, s_name in enumerate(SITES):
            failed_mask = np.zeros(NUM_CELLS, dtype=bool)
            failed_mask[s_idx * SECTORS_PER_SITE : (s_idx + 1) * SECTORS_PER_SITE] = True
            for rep in range(4):
                p = base_powers + rng.normal(0.0, 0.5, size=NUM_CELLS).astype(np.float32)
                p[failed_mask] = FAILED_POWER_DBM
                kpi = compute_kpis(g_mix, tilts, p)
                statuses = np.zeros(NUM_CELLS, dtype=int)
                for j in range(NUM_CELLS):
                    if failed_mask[j]:
                        statuses[j] = 1
                    elif kpi["cell_rlf_ratios"][j] > 0.05 or kpi["cell_mean_sinr_db"][j] < healthy_sinr[j] - 1.5:
                        statuses[j] = 2
                rows.extend(_kpi_to_cell_rows(kpi, seed, split, f"site_{s_name}_{rep}", statuses))

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, encoding="utf-8")
    print(f"Saved {out_csv} ({len(df)} rows)")
    return df


def _add_delta_features(df: pd.DataFrame, normal_baseline: pd.DataFrame) -> pd.DataFrame:
    sub = df[["tower"] + KPI_FEATURES].copy()
    sub["rsrp_delta"] = sub["mean_rsrp_dbm"] - sub["tower"].map(normal_baseline["mean_rsrp_dbm"])
    sub["sinr_delta"] = sub["mean_sinr_db"] - sub["tower"].map(normal_baseline["mean_sinr_db"])
    sub["ue_delta"] = sub["connected_ues"] - sub["tower"].map(normal_baseline["connected_ues"])
    return sub.drop(columns=["tower"])


def train_detector_v2(
    dataset_csv: Path = DATA_DIR / "son_dataset_v2.csv",
    out_model: Path = MODELS_DIR / "fault_detector_v2.pkl",
    force: bool = False,
) -> dict[str, Any]:
    """Train RF + baseline-delta detector on train layouts and evaluate on held-out test layouts."""
    if out_model.exists() and not force:
        print(f"Skipping detector v2 training (exists): {out_model}")
        return joblib.load(out_model)

    df = build_v2_dataset(out_csv=dataset_csv, force=force)
    train_df = df[df["split"] == "train"].copy()
    test_df = df[df["split"] == "test"].copy()

    normal_baseline = (
        train_df[train_df["cell_status"] == 0]
        .groupby("tower")[["mean_rsrp_dbm", "mean_sinr_db", "connected_ues"]]
        .mean()
    )

    X_train = _add_delta_features(train_df, normal_baseline)
    y_train = train_df["cell_status"].astype(int).to_numpy()
    X_test = _add_delta_features(test_df, normal_baseline)
    y_test = test_df["cell_status"].astype(int).to_numpy()

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        class_weight="balanced",
        random_state=42,
    )
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)

    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    rep_dict = classification_report(
        y_test,
        y_pred,
        target_names=["0: Normal", "1: Failed", "2: Degraded"],
        output_dict=True,
    )
    rep_df = pd.DataFrame(rep_dict).transpose().round(3)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    rep_csv = TABLES_DIR / "detector_v2_report.csv"
    rep_md = TABLES_DIR / "detector_v2_report.md"
    rep_df.to_csv(rep_csv, encoding="utf-8")
    rep_md.write_text(rep_df.to_markdown() + "\n", encoding="utf-8")

    # Save confusion matrix figure
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        display_labels=["Normal", "Failed", "Degraded"],
        cmap="Greens",
        ax=ax,
    )
    ax.set_title(f"Fault Detector v2 (Held-Out Layouts, Macro-F1={macro_f1:.3f})", fontweight="bold")
    plt.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    cm_png = FIGURES_DIR / "detector_v2_confusion_matrix.png"
    fig.savefig(cm_png, dpi=200)
    plt.close(fig)

    bundle = {
        "model": rf,
        "baseline": normal_baseline,
        "features": list(X_train.columns),
        "test_macro_f1": macro_f1,
    }
    out_model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_model)
    print(f"Saved {out_model} | Test Macro-F1={macro_f1:.3f} | Report: {rep_csv}")
    return bundle


def predict_failed_mask(bundle: dict[str, Any], kpi: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Predict 3-class statuses and 9-dim boolean failed_mask from current KPI dict."""
    rows = []
    for j, name in enumerate(CELL_NAMES):
        connected = max(int(kpi["cell_loads"][j]) - int(kpi["cell_rlf_counts"][j]), 0)
        rows.append({
            "tower": name,
            "connected_ues": connected,
            "rlf_count": int(kpi["cell_rlf_counts"][j]),
            "rlf_ratio": float(kpi["cell_rlf_ratios"][j]),
            "mean_rsrp_dbm": float(kpi["cell_mean_rsrp_dbm"][j]),
            "mean_sinr_db": float(kpi["cell_mean_sinr_db"][j]),
            "throughput_mbps": float(kpi["cell_throughputs_mbps"][j]),
        })
    df = pd.DataFrame(rows)
    X = _add_delta_features(df, bundle["baseline"])[bundle["features"]]
    preds = bundle["model"].predict(X).astype(int)
    return preds, (preds == 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build v2 fault dataset and train fault_detector_v2.pkl.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    train_detector_v2(force=args.force)


if __name__ == "__main__":
    main()
