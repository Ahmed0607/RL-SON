"""Hybrid PPO v3 + simulated-annealing search (Phase N7).

Protocol: the controller measures the initial outage (1 evaluation), runs the
PPO policy for 5 evaluations and keeps the best configuration seen
("best-of-5"), then refines that configuration with simulated annealing for
``B`` extra evaluations. Total budget on the plot is ``6 + B``.
"""

from __future__ import annotations

import argparse
from typing import Any, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from son.baselines import build_outage_scenarios, simulated_annealing_from
from son.config import DATA_DIR, FIGURES_DIR, TABLES_DIR, VAL_SEEDS
from son.evaluate_v3_rl import METRIC_COLS, rollout_v3
from son.gain_bank import load_gain_bank

EXTRA_BUDGETS = (20, 45, 90, 200)
PPO_BUDGET = 6  # 1 initial outage measurement + 5 policy evaluations
HYBRID_METRIC_COLS = [c for c in METRIC_COLS if c != "rlf_pct"]


def run_hybrid_curve(
    models: Mapping[int, Any],
    split_seeds: Sequence[int] = VAL_SEEDS,
    extra_budgets: Sequence[int] = EXTRA_BUDGETS,
    reward: str = "a",
    out_csv=None,
    force: bool = False,
) -> pd.DataFrame:
    """Evaluate hybrid (PPO best-of-5 warm start + annealing) on validation layouts."""
    out_csv = out_csv or (TABLES_DIR / "budget_curve_hybrid_val.csv")
    if out_csv.exists() and not force:
        print(f"Skipping hybrid curve (exists): {out_csv}")
        return pd.read_csv(out_csv)

    scenarios = build_outage_scenarios()
    max_extra = int(max(extra_budgets))
    checkpoints = tuple(int(b) for b in extra_budgets)
    rows: list[dict[str, Any]] = []

    for layout_seed in split_seeds:
        bank, _ = load_gain_bank(DATA_DIR / f"gain_bank_seed{layout_seed}.npz")
        for outage_type, scenario, mask in scenarios:
            for agent_seed, model in models.items():
                last, best = rollout_v3(model, bank, mask, reward=reward)

                # PPO best-of-5 point (6 total evaluations incl. initial measurement).
                ppo_row = {
                    "layout_seed": int(layout_seed),
                    "outage_type": outage_type,
                    "scenario": scenario,
                    "agent_seed": int(agent_seed),
                    "method": "ppo_v3_best5",
                    "budget": PPO_BUDGET,
                    "extra_budget": 0,
                }
                for col in HYBRID_METRIC_COLS:
                    ppo_row[col] = float(best["kpi"][col])
                rows.append(ppo_row)

                result = simulated_annealing_from(
                    bank,
                    mask,
                    best["tilts"],
                    best["powers"],
                    budget=max_extra,
                    seed=layout_seed + int(agent_seed),
                    checkpoints=checkpoints,
                )
                for extra, snap in sorted(result.curve.items()):
                    row = {
                        "layout_seed": int(layout_seed),
                        "outage_type": outage_type,
                        "scenario": scenario,
                        "agent_seed": int(agent_seed),
                        "method": "hybrid_ppo_v3_sa",
                        "budget": PPO_BUDGET + int(extra),
                        "extra_budget": int(extra),
                    }
                    for col in HYBRID_METRIC_COLS:
                        row[col] = float(snap[col])
                    rows.append(row)

    df = pd.DataFrame(rows)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, encoding="utf-8")
    _write_summary(df, out_csv.with_suffix(".md"))
    return df


def _write_summary(df: pd.DataFrame, out_md) -> None:
    summary = (
        df.groupby(["outage_type", "method", "budget"], as_index=False)["qos_outage_pct"]
        .mean()
        .round(3)
        .sort_values(["outage_type", "budget"])
    )
    out_md.write_text(summary.to_markdown(index=False) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"\nSaved {out_md}")


def plot_budget_curve_v3(df_hybrid: pd.DataFrame, split: str = "val") -> np.ndarray:
    """Classical budget curve + PPO best-of-5 + hybrid points."""
    classical_path = TABLES_DIR / f"budget_curve_{split}.csv"
    classical = pd.read_csv(classical_path) if classical_path.exists() else pd.DataFrame()

    colors = {
        "random_search": "#3498db",
        "coordinate_descent": "#f39c12",
        "simulated_annealing": "#8e44ad",
        "best_of_many": "#2c3e50",
    }
    labels = {
        "random_search": "Random search",
        "coordinate_descent": "Coordinate descent",
        "simulated_annealing": "Simulated annealing",
        "best_of_many": "Random search, 20k (reference)",
    }

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, outage_type, title in zip(
        axes, ("cell", "site"), ("Single-sector outages", "Full-site outages")
    ):
        if not classical.empty:
            sub = classical[classical["outage_type"] == outage_type]
            for method in colors:
                m = sub[sub["method"] == method]
                if m.empty:
                    continue
                agg = m.groupby("budget", as_index=False)["qos_outage_pct"].mean()
                ax.plot(
                    agg["budget"],
                    agg["qos_outage_pct"],
                    marker="o",
                    markersize=3.5,
                    linewidth=1.6,
                    color=colors[method],
                    label=labels[method],
                )

        hybrid = df_hybrid[
            (df_hybrid["outage_type"] == outage_type)
            & (df_hybrid["method"] == "hybrid_ppo_v3_sa")
        ]
        if not hybrid.empty:
            agg = hybrid.groupby("budget", as_index=False)["qos_outage_pct"].mean()
            ax.plot(
                agg["budget"],
                agg["qos_outage_pct"],
                marker="s",
                markersize=5,
                linewidth=2.0,
                color="#e74c3c",
                label="PPO v3 + annealing (hybrid)",
            )

        ppo = df_hybrid[
            (df_hybrid["outage_type"] == outage_type) & (df_hybrid["method"] == "ppo_v3_best5")
        ]
        if not ppo.empty:
            ax.scatter(
                [PPO_BUDGET],
                [float(ppo["qos_outage_pct"].mean())],
                marker="*",
                s=160,
                color="#2ecc71",
                edgecolor="black",
                zorder=5,
                label="PPO v3 (best of 5)",
            )

        ax.set_xscale("log")
        ax.set_xticks([5, 10, 25, 50, 100, 200, 500, 2000, 20000])
        ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
        ax.set_xlabel("Network evaluations (log scale)")
        ax.set_ylabel("QoS outage (%) ↓")
        ax.set_title(title, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=7.5)

    fig.suptitle("Equal-Budget Comparison with PPO v3 and Hybrid (validation layouts)", fontweight="bold")
    plt.tight_layout()
    out_png = FIGURES_DIR / f"budget_curve_{split}_v3.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"Saved figure: {out_png}")
    return np.asarray([out_png])


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid PPO v3 + annealing curve (validation).")
    parser.add_argument("--model-seeds", type=int, nargs="+", default=None)
    parser.add_argument("--reward", default="a")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    from stable_baselines3 import PPO

    from son.config import MODELS_DIR, SEEDS

    seeds = args.model_seeds or list(SEEDS)
    models = {
        s: PPO.load(MODELS_DIR / f"ppo_v3_seed{s}.zip", device="cpu")
        for s in seeds
        if (MODELS_DIR / f"ppo_v3_seed{s}.zip").exists()
    }
    if not models:
        raise FileNotFoundError("No models/ppo_v3_seed*.zip found; train PPO v3 first.")
    df = run_hybrid_curve(models, reward=args.reward, force=args.force)
    plot_budget_curve_v3(df)


if __name__ == "__main__":
    main()
