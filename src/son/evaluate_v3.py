"""Evaluate SAC v3 on held-out layouts and build comparison_v3 CSV/Markdown/figure."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import SAC

from son.baselines import build_outage_scenarios
from son.config import (
    DATA_DIR,
    FIGURES_DIR,
    GAIN_BANK_TEST_SEEDS,
    MODELS_DIR,
    SEEDS,
    TABLES_DIR,
)
from son.evaluate import _eval_ppo_v2_on_scenario
from son.gain_bank import load_gain_bank

METRIC_COLS = ["qos_outage_pct", "mean_sinr_db", "p05_sinr_db", "p50_sinr_db", "throughput_mbps"]
METHOD_ORDER = ["no_action", "max_power", "greedy_tilt", "random_search", "ppo_v1", "ppo_v2", "sac_v3"]


def evaluate_sac_models(
    test_seeds: Sequence[int] = GAIN_BANK_TEST_SEEDS,
    sac_seeds: Sequence[int] = SEEDS,
) -> pd.DataFrame:
    """Roll out each SAC v3 model on every held-out layout/scenario (same protocol as PPO v2)."""
    models = {
        s: SAC.load(MODELS_DIR / f"sac_v3_seed{s}.zip", device="cpu")
        for s in sac_seeds
        if (MODELS_DIR / f"sac_v3_seed{s}.zip").exists()
    }
    if not models:
        raise FileNotFoundError("No SAC v3 models found in models/. Train them first.")

    scenarios = build_outage_scenarios()
    rows = []
    for l_seed in test_seeds:
        bank, _ = load_gain_bank(DATA_DIR / f"gain_bank_seed{l_seed}.npz")
        for s_type, s_name, mask in scenarios:
            for a_seed, model in models.items():
                # SAC shares the SB3 predict/replay-free deterministic rollout interface with PPO.
                kpi = _eval_ppo_v2_on_scenario(model, bank, mask)
                rows.append({
                    "layout_seed": int(l_seed),
                    "outage_type": s_type,
                    "scenario": s_name,
                    "method": "sac_v3",
                    "agent_seed": int(a_seed),
                    "qos_outage_pct": float(kpi["qos_outage_pct"]),
                    "mean_sinr_db": float(kpi["mean_sinr_db"]),
                    "p05_sinr_db": float(kpi["p05_sinr_db"]),
                    "p50_sinr_db": float(kpi["p50_sinr_db"]),
                    "throughput_mbps": float(kpi["throughput_mbps"]),
                })
    return pd.DataFrame(rows)


def summarize_sac(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Average across layouts/scenarios per seed, then report mean ± std across seeds."""
    per_seed = raw_df.groupby(["outage_type", "agent_seed"], as_index=False)[METRIC_COLS].mean()
    rows = []
    for o_type, grp in per_seed.groupby("outage_type"):
        row = {"outage_type": o_type, "method": "sac_v3", "n_agent_seeds": len(grp)}
        for col in METRIC_COLS:
            row[f"{col}_mean"] = round(float(grp[col].mean()), 2)
            row[f"{col}_std"] = round(float(grp[col].std(ddof=1)), 2) if len(grp) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def _pretty_markdown(comp_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in comp_df.iterrows():
        def fmt(col: str) -> str:
            if r["n_agent_seeds"] > 1:
                return f"{r[col + '_mean']:.2f} ± {r[col + '_std']:.2f}"
            return f"{r[col + '_mean']:.2f}"

        rows.append({
            "Outage": r["outage_type"],
            "Method": r["method"],
            "QoS Outage (%)": fmt("qos_outage_pct"),
            "Mean SINR (dB)": fmt("mean_sinr_db"),
            "P5 SINR (dB)": fmt("p05_sinr_db"),
            "P50 SINR (dB)": fmt("p50_sinr_db"),
            "Throughput (Mbps)": fmt("throughput_mbps"),
        })
    return pd.DataFrame(rows)


def _plot_v3_bars(comp_df: pd.DataFrame, out_png: Path) -> None:
    methods = METHOD_ORDER
    labels = ["No Action", "Max Power", "Greedy Tilt", "Random (2k)", "PPO v1", "PPO v2", "SAC v3"]
    colors = ["#e74c3c", "#95a5a6", "#f39c12", "#3498db", "#9b59b6", "#2ecc71", "#8e44ad"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    for ax, o_type, title in zip(
        axes,
        ["cell", "site"],
        ["Single-Sector Outages (9 cells × 3 layouts)", "Full-Site Outages (3 sites × 3 layouts)"],
    ):
        sub = comp_df[comp_df["outage_type"] == o_type].set_index("method")
        vals = [sub.loc[m, "qos_outage_pct_mean"] if m in sub.index else 0.0 for m in methods]
        errs = [sub.loc[m, "qos_outage_pct_std"] if m in sub.index else 0.0 for m in methods]
        x = np.arange(len(methods))
        bars = ax.bar(x, vals, yerr=errs, capsize=4, color=colors, edgecolor="black", alpha=0.9)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.8,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_ylabel("QoS Outage (%) ↓")
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(0, max(vals) * 1.2)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"Saved figure: {out_png}")


def run_v3_evaluation(
    test_seeds: Sequence[int] = GAIN_BANK_TEST_SEEDS,
    sac_seeds: Sequence[int] = SEEDS,
    force: bool = False,
) -> pd.DataFrame:
    """Build results/tables/comparison_v3.csv (+ .md) and results/figures/before_after_bars_v3.png."""
    out_csv = TABLES_DIR / "comparison_v3.csv"
    raw_csv = TABLES_DIR / "comparison_v3_raw.csv"
    if out_csv.exists() and raw_csv.exists() and not force:
        print(f"Skipping SAC v3 evaluation (exists): {out_csv}")
        return pd.read_csv(out_csv)

    raw_df = evaluate_sac_models(test_seeds=test_seeds, sac_seeds=sac_seeds)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(raw_csv, index=False, encoding="utf-8")

    # v2 reference table already contains validated, unchanged baseline/PPO rows.
    comp_v2 = pd.read_csv(TABLES_DIR / "comparison_heldout.csv")
    comp_df = pd.concat([comp_v2, summarize_sac(raw_df)], ignore_index=True)
    comp_df["_outage_order"] = comp_df["outage_type"].map({"cell": 0, "site": 1})
    method_order = {m: i for i, m in enumerate(METHOD_ORDER)}
    comp_df["_method_order"] = comp_df["method"].map(method_order)
    comp_df = (
        comp_df.sort_values(["_outage_order", "_method_order"])
        .drop(columns=["_outage_order", "_method_order"])
        .reset_index(drop=True)
    )
    comp_df.to_csv(out_csv, index=False, encoding="utf-8")

    pretty_df = _pretty_markdown(comp_df)
    md_path = out_csv.with_suffix(".md")
    md_path.write_text(pretty_df.to_markdown(index=False) + "\n", encoding="utf-8")
    print(f"Saved {out_csv} and {md_path}")
    print(pretty_df.to_markdown(index=False))

    _plot_v3_bars(comp_df, FIGURES_DIR / "before_after_bars_v3.png")
    return comp_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SAC v3 vs baselines on held-out layouts.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    run_v3_evaluation(force=args.force)


if __name__ == "__main__":
    main()
