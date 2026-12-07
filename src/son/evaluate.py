"""Evaluate baselines, PPO v1, and PPO v2 (mean ± std across seeds) on held-out layouts."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from son.baselines import (
    build_outage_scenarios,
    eval_greedy_tilt,
    eval_max_power,
    eval_no_action,
    eval_random_search,
)
from son.config import (
    DATA_DIR,
    DEFAULT_POWER_DBM,
    DEFAULT_TILT_DEG,
    FAILED_POWER_DBM,
    FIGURES_DIR,
    GAIN_BANK_TEST_SEEDS,
    MODELS_DIR,
    NUM_CELLS,
    POWER_MAX_DBM,
    POWER_MIN_DBM,
    SECTORS_PER_SITE,
    SEEDS,
    TABLES_DIR,
    TILT_LEVELS,
    V1_PPO_PATH,
)
from son.envs import SonCompensationEnv
from son.gain_bank import load_gain_bank
from son.kpi import compute_kpis, mix_gain_bank


def _eval_ppo_v1_on_scenario(model: PPO, gain_bank: dict[float, np.ndarray], s_type: str, s_idx: int, failed_mask: np.ndarray) -> dict:
    """Run v1 PPO (site_id observation) on a single scenario."""
    tilt_levels = np.asarray(TILT_LEVELS, dtype=np.float32)
    tilts = np.full(NUM_CELLS, DEFAULT_TILT_DEG, dtype=np.float32)
    powers = np.full(NUM_CELLS, DEFAULT_POWER_DBM, dtype=np.float32)
    powers[failed_mask] = FAILED_POWER_DBM
    site_id = s_idx if s_type == "site" else s_idx // SECTORS_PER_SITE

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
        powers = POWER_MIN_DBM + (act[NUM_CELLS:] + 1.0) / 2.0 * (POWER_MAX_DBM - POWER_MIN_DBM)
        powers[failed_mask] = FAILED_POWER_DBM
        kpi = compute_kpis(mix_gain_bank(gain_bank, tilts), tilts, powers)
    return kpi


def _eval_ppo_v2_on_scenario(model: PPO, gain_bank: dict[float, np.ndarray], failed_mask: np.ndarray) -> dict:
    """Run v2 PPO (failed_mask observation) on a single scenario."""
    env = SonCompensationEnv([gain_bank])
    obs, _ = env.reset(options={"bank_idx": 0, "failed_mask": failed_mask})
    for _ in range(env.max_steps):
        act, _ = model.predict(obs, deterministic=True)
        obs, _, _, _, info = env.step(act)
    return info


def run_evaluation(
    test_seeds: Sequence[int] = GAIN_BANK_TEST_SEEDS,
    ppo_seeds: Sequence[int] = SEEDS,
    n_random: int = 2000,
    force: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate all methods on held-out layouts and save CSV + Markdown + figures."""
    comp_csv = TABLES_DIR / "comparison_heldout.csv"
    raw_csv = TABLES_DIR / "comparison_raw.csv"
    if comp_csv.exists() and raw_csv.exists() and not force:
        print(f"Skipping evaluation (exists): {comp_csv}")
        return pd.read_csv(raw_csv), pd.read_csv(comp_csv)

    scenarios = build_outage_scenarios()
    ppo_v1 = PPO.load(V1_PPO_PATH, device="cpu") if V1_PPO_PATH.exists() else None
    ppo_v2_models = {
        s: PPO.load(MODELS_DIR / f"ppo_v2_seed{s}.zip", device="cpu")
        for s in ppo_seeds
        if (MODELS_DIR / f"ppo_v2_seed{s}.zip").exists()
    }

    rows = []
    for l_seed in test_seeds:
        bank, _ = load_gain_bank(DATA_DIR / f"gain_bank_seed{l_seed}.npz")
        for idx, (s_type, s_name, mask) in enumerate(scenarios):
            s_idx = idx if s_type == "site" else idx - 3
            base_methods = {
                "no_action": eval_no_action(bank, mask),
                "max_power": eval_max_power(bank, mask),
                "greedy_tilt": eval_greedy_tilt(bank, mask),
                "random_search": eval_random_search(bank, mask, n_samples=n_random, seed=l_seed),
            }
            if ppo_v1 is not None:
                base_methods["ppo_v1"] = _eval_ppo_v1_on_scenario(ppo_v1, bank, s_type, s_idx, mask)

            for m_name, kpi in base_methods.items():
                rows.append({
                    "layout_seed": int(l_seed),
                    "outage_type": s_type,
                    "scenario": s_name,
                    "method": m_name,
                    "agent_seed": -1,
                    "qos_outage_pct": float(kpi["qos_outage_pct"]),
                    "mean_sinr_db": float(kpi["mean_sinr_db"]),
                    "p05_sinr_db": float(kpi["p05_sinr_db"]),
                    "p50_sinr_db": float(kpi["p50_sinr_db"]),
                    "throughput_mbps": float(kpi["throughput_mbps"]),
                })

            for a_seed, model in ppo_v2_models.items():
                kpi = _eval_ppo_v2_on_scenario(model, bank, mask)
                rows.append({
                    "layout_seed": int(l_seed),
                    "outage_type": s_type,
                    "scenario": s_name,
                    "method": "ppo_v2",
                    "agent_seed": int(a_seed),
                    "qos_outage_pct": float(kpi["qos_outage_pct"]),
                    "mean_sinr_db": float(kpi["mean_sinr_db"]),
                    "p05_sinr_db": float(kpi["p05_sinr_db"]),
                    "p50_sinr_db": float(kpi["p50_sinr_db"]),
                    "throughput_mbps": float(kpi["throughput_mbps"]),
                })

    raw_df = pd.DataFrame(rows)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(raw_csv, index=False, encoding="utf-8")

    # Aggregate: for ppo_v2 compute per-seed average first, then mean ± std across seeds
    per_seed = (
        raw_df.groupby(["outage_type", "method", "agent_seed"], as_index=False)[
            ["qos_outage_pct", "mean_sinr_db", "p05_sinr_db", "p50_sinr_db", "throughput_mbps"]
        ]
        .mean()
    )
    summary_rows = []
    for (o_type, method), grp in per_seed.groupby(["outage_type", "method"]):
        row = {"outage_type": o_type, "method": method, "n_agent_seeds": len(grp)}
        for col in ["qos_outage_pct", "mean_sinr_db", "p05_sinr_db", "p50_sinr_db", "throughput_mbps"]:
            m = float(grp[col].mean())
            sd = float(grp[col].std(ddof=1)) if len(grp) > 1 else 0.0
            row[f"{col}_mean"] = round(m, 2)
            row[f"{col}_std"] = round(sd, 2)
        summary_rows.append(row)

    comp_df = pd.DataFrame(summary_rows)
    comp_df.to_csv(comp_csv, index=False, encoding="utf-8")

    # Pretty Markdown table with mean ± std for ppo_v2
    pretty_rows = []
    for _, r in comp_df.iterrows():
        def fmt(col: str) -> str:
            if r["n_agent_seeds"] > 1:
                return f"{r[col + '_mean']:.2f} ± {r[col + '_std']:.2f}"
            return f"{r[col + '_mean']:.2f}"

        pretty_rows.append({
            "Outage": r["outage_type"],
            "Method": r["method"],
            "QoS Outage (%)": fmt("qos_outage_pct"),
            "Mean SINR (dB)": fmt("mean_sinr_db"),
            "P5 SINR (dB)": fmt("p05_sinr_db"),
            "P50 SINR (dB)": fmt("p50_sinr_db"),
            "Throughput (Mbps)": fmt("throughput_mbps"),
        })
    pretty_df = pd.DataFrame(pretty_rows)
    comp_md = comp_csv.with_suffix(".md")
    comp_md.write_text(pretty_df.to_markdown(index=False) + "\n", encoding="utf-8")
    print(f"Saved {comp_csv} and {comp_md}")
    print(pretty_df.to_markdown(index=False))

    _plot_comparison_bars(comp_df, FIGURES_DIR / "before_after_bars.png")
    return raw_df, comp_df


def _plot_comparison_bars(comp_df: pd.DataFrame, out_png: Path) -> None:
    methods = ["no_action", "max_power", "greedy_tilt", "random_search", "ppo_v1", "ppo_v2"]
    labels = ["No Action", "Max Power", "Greedy Tilt", "Random (2k)", "PPO v1", "PPO v2"]
    colors = ["#e74c3c", "#95a5a6", "#f39c12", "#3498db", "#9b59b6", "#2ecc71"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, o_type, title in zip(axes, ["cell", "site"], ["Single-Sector Outages (9 cells × 3 layouts)", "Full-Site Outages (3 sites × 3 layouts)"]):
        sub = comp_df[comp_df["outage_type"] == o_type].set_index("method")
        vals = [sub.loc[m, "qos_outage_pct_mean"] if m in sub.index else 0.0 for m in methods]
        errs = [sub.loc[m, "qos_outage_pct_std"] if m in sub.index else 0.0 for m in methods]
        x = np.arange(len(methods))
        bars = ax.bar(x, vals, yerr=errs, capsize=4, color=colors, edgecolor="black", alpha=0.9)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all SON methods on held-out layouts.")
    parser.add_argument("--n-random", type=int, default=2000)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    run_evaluation(n_random=args.n_random, force=args.force)


if __name__ == "__main__":
    main()
