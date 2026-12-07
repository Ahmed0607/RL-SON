"""Equal-evaluation-budget comparison of search baselines (Phase M)."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from son.baselines import (
    best_of_many,
    build_outage_scenarios,
    coordinate_descent,
    random_search,
    simulated_annealing,
)
from son.config import (
    DATA_DIR,
    FIGURES_DIR,
    TABLES_DIR,
    TRAIN_SEEDS_V3,
    VAL_SEEDS,
    assert_no_test_seeds,
)
from son.gain_bank import load_gain_bank

BUDGETS = (5, 10, 25, 50, 100, 500, 2_000, 20_000)
METHODS = ("random_search", "coordinate_descent", "simulated_annealing", "best_of_many")


def _rows_for_scenario(
    split: str,
    layout_seed: int,
    outage_type: str,
    scenario: str,
    bank,
    mask: np.ndarray,
    budgets: Sequence[int],
) -> list[dict]:
    max_budget = int(max(budgets))
    checkpoints = tuple(int(b) for b in budgets)
    rows = []

    results = {
        "random_search": random_search(bank, mask, budget=max_budget, seed=layout_seed, checkpoints=checkpoints),
        "coordinate_descent": coordinate_descent(bank, mask, budget=max_budget, checkpoints=checkpoints),
        "simulated_annealing": simulated_annealing(bank, mask, budget=max_budget, seed=layout_seed, checkpoints=checkpoints),
        "best_of_many": best_of_many(bank, mask, budget=max_budget, seed=layout_seed + 7, checkpoints=(max_budget,)),
    }

    for method, result in results.items():
        for budget, snap in sorted(result.curve.items()):
            rows.append({
                "split": split,
                "layout_seed": int(layout_seed),
                "outage_type": outage_type,
                "scenario": scenario,
                "method": method,
                "budget": int(budget),
                "n_evaluations": int(budget),
                "qos_outage_pct": float(snap["qos_outage_pct"]),
                "mean_sinr_db": float(snap["mean_sinr_db"]),
                "p05_sinr_db": float(snap["p05_sinr_db"]),
                "p50_sinr_db": float(snap["p50_sinr_db"]),
                "throughput_mbps": float(snap["throughput_mbps"]),
            })
    return rows


def _forward_fill_rows(rows: list[dict], budgets: Sequence[int]) -> pd.DataFrame:
    """Carry each method's best-so-far result forward to every later budget.

    A search that converged early (e.g. coordinate descent after ~100 evaluations)
    still holds its best configuration at budget 500, so "best found within b
    evaluations" must repeat the last recorded snapshot instead of dropping the row.
    """
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    budgets = sorted({int(b) for b in budgets})
    grouped = df.groupby(
        ["split", "layout_seed", "outage_type", "scenario", "method"],
        sort=False,
    )
    out: list[dict] = []
    for _, group in grouped:
        recorded = group.sort_values("budget").set_index("budget")
        for budget in budgets:
            eligible = [c for c in recorded.index if c <= budget]
            if not eligible:
                continue
            row = recorded.loc[max(eligible)].to_dict()
            row["budget"] = budget
            row["n_evaluations"] = budget
            out.append(row)
    return pd.DataFrame(out)


def _plot_curve(df: pd.DataFrame, split: str, out_png: Path) -> None:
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
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), sharey=False)
    for ax, outage_type, title in zip(
        axes,
        ("cell", "site"),
        ("Single-sector outages", "Full-site outages"),
    ):
        sub = df[df["outage_type"] == outage_type]
        for method in METHODS:
            m = sub[sub["method"] == method]
            if m.empty:
                continue
            agg = m.groupby("budget", as_index=False)["qos_outage_pct"].mean()
            ax.plot(
                agg["budget"],
                agg["qos_outage_pct"],
                marker="o",
                markersize=4,
                linewidth=1.8,
                color=colors[method],
                label=labels[method],
            )
        ax.set_xscale("log")
        ax.set_xticks(list(BUDGETS))
        ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
        ax.set_xlabel("Network evaluations (log scale)")
        ax.set_ylabel("QoS outage (%) ↓")
        ax.set_title(title, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        handles, legend_labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=8)
    fig.suptitle(f"Equal-Budget Baseline Comparison ({split} layouts)", fontweight="bold")
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"Saved figure: {out_png}")


def _rows_for_layout(
    split: str,
    layout_seed: int,
    budgets: Sequence[int],
) -> list[dict]:
    """All 12 outage-scenario rows for one layout (worker for parallel runs)."""
    scenarios = build_outage_scenarios()
    bank, _ = load_gain_bank(DATA_DIR / f"gain_bank_seed{layout_seed}.npz")
    rows = []
    for outage_type, scenario, mask in scenarios:
        rows.extend(
            _rows_for_scenario(split, layout_seed, outage_type, scenario, bank, mask, budgets)
        )
    return rows


def run_budget_curve(
    split: str = "val",
    seeds: Sequence[int] | None = None,
    budgets: Sequence[int] = BUDGETS,
    force: bool = False,
    jobs: int = 1,
    refill: bool = False,
) -> pd.DataFrame:
    """Evaluate budgeted baselines on a layout split and save CSV + PNG."""
    if seeds is None:
        seeds = VAL_SEEDS if split == "val" else TRAIN_SEEDS_V3
    seeds = tuple(int(s) for s in seeds)
    assert_no_test_seeds(seeds)

    out_csv = TABLES_DIR / f"budget_curve_{split}.csv"
    out_png = FIGURES_DIR / f"budget_curve_{split}.png"
    if refill and out_csv.exists():
        raw = pd.read_csv(out_csv)
        budgets = tuple(sorted(int(b) for b in raw["budget"].unique()))
        df = _forward_fill_rows(raw.to_dict("records"), budgets)
        _write_outputs(df, split, out_csv, out_png)
        return df
    if out_csv.exists() and out_png.exists() and not force:
        print(f"Skipping budget curve (exists): {out_csv}")
        return pd.read_csv(out_csv)

    budgets = tuple(int(b) for b in budgets)
    rows = []
    if jobs > 1 and len(seeds) > 1:
        with ProcessPoolExecutor(max_workers=min(int(jobs), len(seeds))) as pool:
            futures = [pool.submit(_rows_for_layout, split, s, budgets) for s in seeds]
            for future in futures:
                rows.extend(future.result())
    else:
        for layout_seed in seeds:
            rows.extend(_rows_for_layout(split, layout_seed, budgets))

    df = _forward_fill_rows(rows, budgets)
    _write_outputs(df, split, out_csv, out_png)
    return df


def _write_outputs(df: pd.DataFrame, split: str, out_csv: Path, out_png: Path) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df = df.sort_values(["outage_type", "method", "budget", "layout_seed", "scenario"])
    df.to_csv(out_csv, index=False, encoding="utf-8")
    _plot_curve(df, split, out_png)

    summary = (
        df.groupby(["outage_type", "method", "budget"], as_index=False)["qos_outage_pct"]
        .mean()
        .round(3)
    )
    out_md = TABLES_DIR / f"budget_curve_{split}.md"
    out_md.write_text(summary.to_markdown(index=False) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"\nSaved {out_csv} ({len(df)} rows) and {out_md}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Equal-evaluation-budget baseline comparison.")
    parser.add_argument("--split", choices=["val", "train"], default="val")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--budgets", type=int, nargs="+", default=list(BUDGETS))
    parser.add_argument("--jobs", type=int, default=1, help="Parallel worker processes (one per layout).")
    parser.add_argument(
        "--refill",
        action="store_true",
        help="Re-process an existing CSV with best-so-far forward fill and redraw.",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    run_budget_curve(
        split=args.split,
        seeds=args.seeds,
        budgets=args.budgets,
        force=args.force,
        jobs=args.jobs,
        refill=args.refill,
    )


if __name__ == "__main__":
    main()
