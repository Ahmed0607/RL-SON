"""Phase R: final test evaluation on the frozen layouts ``201-203``.

This is the only script allowed to read the test layouts. It must be run
**exactly once**, after all models are frozen, and it refuses to overwrite its
own outputs unless ``--force --force-reason`` is supplied (the reason is
recorded in ``STATUS.md``).

It evaluates:

* classical baselines: ``no_action``, ``max_power``, ``greedy_tilt``,
  ``random_search(2000)`` and ``simulated_annealing(2000)``, using the exact
  definitions from :mod:`son.baselines`;
* the five frozen PPO v3 agents (last step and best-of-5);
* the hybrid (PPO best-of-5 warm start + annealing) at total budgets
  26 / 51 / 96 / 206, the same budgets used on validation;
* the closed loop detector v3 -> PPO v3 at 1.5 dB measurement noise on a fixed
  75% UE subset, comparing the oracle mask with the detected control mask;
* the Phase P stress axes (double cells, UE density, start configuration,
  detector noise) with the frozen models and no retraining;
* paired bootstrap 95% confidence intervals over ``(layout x scenario)`` for
  the difference to ``random_search(2000)`` and ``simulated_annealing(2000)``.

Every final artifact is written with a ``final_`` prefix under ``results/``.
The ``--dry-run`` mode reuses the same code paths with validation layouts
401-403 and tiny budgets, refuses to touch 201-203, and writes ``dryrun_``
artifacts under ``results/runs/`` so it can never be mistaken for the final run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import joblib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from son.baselines import (
    build_outage_scenarios,
    eval_greedy_tilt,
    eval_max_power,
    eval_no_action,
    random_search,
    simulated_annealing,
)
from son.closed_loop_v3 import _default_kpi, _noisy_kpi
from son.config import (
    DATA_DIR,
    FIGURES_DIR,
    GAIN_BANK_TEST_SEEDS,
    MODELS_DIR,
    RUNS_DIR,
    SEEDS,
    TABLES_DIR,
    TRAIN_SEEDS_V3,
    VAL_SEEDS,
)
from son.detector_v3 import control_mask_v3, predict_statuses_v3
from son.evaluate_v3_rl import (
    METRIC_COLS,
    evaluate_models_on_split,
    rollout_v3,
    summarize_models,
)
from son.gain_bank import load_gain_bank
from son.hybrid_v3 import EXTRA_BUDGETS, PPO_BUDGET, run_hybrid_curve
from son.stress_v3 import _ue_subset, plot_stress, run_stress_tests

# Equal-budget checkpoints for the classical curves. The final reference points
# are random_search(2000) and simulated_annealing(2000), as on validation.
CLASSICAL_BUDGETS = (5, 10, 25, 50, 100, 500, 2_000)
RANDOM_BUDGET = 2_000
SA_BUDGET = 2_000
HYBRID_TOTAL_BUDGETS = tuple(PPO_BUDGET + int(b) for b in EXTRA_BUDGETS)  # 26/51/96/206
CLOSED_LOOP_NOISE_DB = 1.5
CLOSED_LOOP_UE_FRACTION = 0.75
N_BOOTSTRAP = 10_000
BOOTSTRAP_SEED = 12345

# Dry-run settings: validation layouts only, small budgets, same code paths.
DRY_RUN_SEEDS = tuple(VAL_SEEDS)
DRY_RUN_BUDGETS = (5, 10, 20)
DRY_RUN_RANDOM_BUDGET = 20
DRY_RUN_SA_BUDGET = 20
DRY_RUN_EXTRA_BUDGETS = (2, 5)
DRY_RUN_N_BOOTSTRAP = 200

PPO_METHODS = ("ppo_v3_last", "ppo_v3_best5")
HYBRID_METHOD = "hybrid_ppo_v3_sa"


# --------------------------------------------------------------------- guard
def output_paths(
    tables_dir: Path = TABLES_DIR,
    figures_dir: Path = FIGURES_DIR,
    prefix: str = "final_",
) -> list[Path]:
    """Every artifact this script writes (used for the overwrite guard)."""
    names = [
        f"{prefix}baselines.csv",
        f"{prefix}baselines.md",
        f"{prefix}ppo.csv",
        f"{prefix}ppo_raw.csv",
        f"{prefix}ppo.md",
        f"{prefix}budget.csv",
        f"{prefix}budget.md",
        f"{prefix}hybrid.csv",
        f"{prefix}hybrid.md",
        f"{prefix}closed_loop.csv",
        f"{prefix}closed_loop.md",
        f"{prefix}stress.csv",
        f"{prefix}stress.md",
        f"{prefix}stress_raw.csv",
        f"{prefix}bootstrap.csv",
        f"{prefix}bootstrap.md",
        f"{prefix}comparison.csv",
        f"{prefix}comparison.md",
        f"{prefix}manifest.json",
    ]
    figures = [
        f"{prefix}comparison.png",
        f"{prefix}budget.png",
        f"{prefix}stress.png",
        f"{prefix}closed_loop.png",
    ]
    return [Path(tables_dir) / n for n in names] + [Path(figures_dir) / n for n in figures]


def guard_outputs(paths: Sequence[Path], force: bool, force_reason: str | None) -> None:
    """Refuse to overwrite existing final artifacts unless explicitly forced.

    ``--force`` alone is not enough: a written reason is required so the rerun
    can be documented in ``STATUS.md`` (Phase R is supposed to run once).
    """
    if force and not (force_reason and force_reason.strip()):
        raise ValueError("--force requires --force-reason explaining the documented bug")
    existing = [str(p) for p in paths if Path(p).exists()]
    if existing and not force:
        raise FileExistsError(
            "Final evaluation outputs already exist; refusing to overwrite. "
            "Use --force --force-reason only for a documented bug. Existing: "
            + ", ".join(existing)
        )


def validate_test_layouts(seeds: Sequence[int]) -> tuple[int, ...]:
    """Phase R must evaluate exactly the frozen test layouts 201-203."""
    seeds = tuple(int(s) for s in seeds)
    if set(seeds) != set(GAIN_BANK_TEST_SEEDS) or len(seeds) != len(GAIN_BANK_TEST_SEEDS):
        raise ValueError(
            f"Phase R must use exactly the test layouts {GAIN_BANK_TEST_SEEDS}; got {seeds}"
        )
    return seeds


def validate_dry_run_layouts(seeds: Sequence[int]) -> tuple[int, ...]:
    """Dry runs may use train/validation layouts but must never touch test seeds."""
    seeds = tuple(int(s) for s in seeds)
    if not seeds:
        raise ValueError("dry run needs at least one layout")
    if set(seeds) & set(GAIN_BANK_TEST_SEEDS):
        raise ValueError(f"dry run must not use test layouts {GAIN_BANK_TEST_SEEDS}; got {seeds}")
    allowed = set(VAL_SEEDS) | set(TRAIN_SEEDS_V3)
    bad = sorted(set(seeds) - allowed)
    if bad:
        raise ValueError(f"dry run layouts must be train/validation layouts; unknown {bad}")
    return seeds


# ------------------------------------------------------------------ helpers
def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _metric_row(
    *,
    layout_seed: int,
    outage_type: str,
    scenario: str,
    method: str,
    kpi: Mapping[str, Any],
    agent_seed: int | None = None,
    budget: int | None = None,
    n_evaluations: int | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "layout_seed": int(layout_seed),
        "outage_type": outage_type,
        "scenario": scenario,
        "method": method,
        "agent_seed": -1 if agent_seed is None else int(agent_seed),
    }
    if budget is not None:
        row["budget"] = int(budget)
    if n_evaluations is not None:
        row["n_evaluations"] = int(n_evaluations)
    for col in METRIC_COLS:
        row[col] = float(kpi[col]) if col in kpi else float("nan")
    return row


def _classical_rows(
    bank: Mapping[float, np.ndarray],
    layout_seed: int,
    outage_type: str,
    scenario: str,
    mask: np.ndarray,
    budgets: Sequence[int] = CLASSICAL_BUDGETS,
    random_budget: int = RANDOM_BUDGET,
    sa_budget: int = SA_BUDGET,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(final baseline rows, budget-curve rows)`` for one scenario."""
    final_rows: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []

    final_rows.append(
        _metric_row(
            layout_seed=layout_seed,
            outage_type=outage_type,
            scenario=scenario,
            method="no_action",
            kpi=eval_no_action(bank, mask),
            n_evaluations=1,
        )
    )
    final_rows.append(
        _metric_row(
            layout_seed=layout_seed,
            outage_type=outage_type,
            scenario=scenario,
            method="max_power",
            kpi=eval_max_power(bank, mask),
            n_evaluations=1,
        )
    )
    final_rows.append(
        _metric_row(
            layout_seed=layout_seed,
            outage_type=outage_type,
            scenario=scenario,
            method="greedy_tilt",
            kpi=eval_greedy_tilt(bank, mask),
            # initial configuration + 2 passes x 5 tilt levels per healthy cell
            n_evaluations=1 + 2 * 5 * int(np.sum(~mask)),
        )
    )

    rs = random_search(
        bank,
        mask,
        budget=int(random_budget),
        seed=int(layout_seed),
        checkpoints=tuple(int(b) for b in budgets),
    )
    sa = simulated_annealing(
        bank,
        mask,
        budget=int(sa_budget),
        seed=int(layout_seed),
        checkpoints=tuple(int(b) for b in budgets),
    )
    for method, result in (("random_search", rs), ("simulated_annealing", sa)):
        for budget, snap in sorted(result.curve.items()):
            row = {
                "layout_seed": int(layout_seed),
                "outage_type": outage_type,
                "scenario": scenario,
                "method": method,
                "budget": int(budget),
                "n_evaluations": int(budget),
            }
            for col in ("qos_outage_pct", "mean_sinr_db", "p05_sinr_db", "p50_sinr_db", "throughput_mbps"):
                row[col] = float(snap[col])
            curve_rows.append(row)

    final_rows.append(
        _metric_row(
            layout_seed=layout_seed,
            outage_type=outage_type,
            scenario=scenario,
            method=f"random_search_{int(random_budget)}",
            kpi=rs.best_kpi,
            budget=int(random_budget),
            n_evaluations=int(random_budget),
        )
    )
    final_rows.append(
        _metric_row(
            layout_seed=layout_seed,
            outage_type=outage_type,
            scenario=scenario,
            method=f"simulated_annealing_{int(sa_budget)}",
            kpi=sa.best_kpi,
            budget=int(sa_budget),
            n_evaluations=int(sa_budget),
        )
    )
    return final_rows, curve_rows


def _evaluate_classical(
    layout_seeds: Sequence[int],
    budgets: Sequence[int] = CLASSICAL_BUDGETS,
    random_budget: int = RANDOM_BUDGET,
    sa_budget: int = SA_BUDGET,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    scenarios = build_outage_scenarios()
    final_rows: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []
    for layout_seed in layout_seeds:
        bank, _ = load_gain_bank(DATA_DIR / f"gain_bank_seed{layout_seed}.npz")
        for outage_type, scenario, mask in scenarios:
            f_rows, c_rows = _classical_rows(
                bank,
                int(layout_seed),
                outage_type,
                scenario,
                mask,
                budgets=budgets,
                random_budget=random_budget,
                sa_budget=sa_budget,
            )
            final_rows.extend(f_rows)
            curve_rows.extend(c_rows)
    return pd.DataFrame(final_rows), pd.DataFrame(curve_rows)


def _closed_loop_rows(
    detector: Mapping[str, Any],
    models: Mapping[int, Any],
    layout_seeds: Sequence[int],
    noise_db: float = CLOSED_LOOP_NOISE_DB,
    ue_fraction: float = CLOSED_LOOP_UE_FRACTION,
    reward: str = "b",
) -> pd.DataFrame:
    """Detector v3 -> PPO v3 closed loop at ``noise_db`` on a fixed UE subset."""
    scenarios = build_outage_scenarios()
    rows: list[dict[str, Any]] = []
    for layout_seed in layout_seeds:
        bank, _ = load_gain_bank(DATA_DIR / f"gain_bank_seed{layout_seed}.npz")
        ue_idx = _ue_subset(int(layout_seed), float(ue_fraction))
        healthy_kpi = _default_kpi(bank, ue_indices=ue_idx)
        rng = np.random.default_rng(31415 + int(layout_seed))
        for outage_type, scenario, true_mask in scenarios:
            kpi_noisy = _noisy_kpi(bank, true_mask, noise_db, rng, ue_indices=ue_idx)
            statuses, pred_mask = predict_statuses_v3(
                detector, kpi_noisy, baseline_kpi=healthy_kpi
            )
            control_mask = control_mask_v3(statuses)
            for agent_seed, model in models.items():
                _, oracle = rollout_v3(
                    model,
                    bank,
                    true_mask,
                    reward=reward,
                    ue_indices=ue_idx,
                    physical_failed_mask=true_mask,
                )
                _, detected = rollout_v3(
                    model,
                    bank,
                    control_mask,
                    reward=reward,
                    ue_indices=ue_idx,
                    physical_failed_mask=true_mask,
                )
                rows.append(
                    {
                        "layout_seed": int(layout_seed),
                        "outage_type": outage_type,
                        "scenario": scenario,
                        "agent_seed": int(agent_seed),
                        "noise_db": float(noise_db),
                        "ue_fraction": float(ue_fraction),
                        "mask_exact": int(np.array_equal(pred_mask, true_mask)),
                        "control_mask_exact": int(np.array_equal(control_mask, true_mask)),
                        "n_false_alarms": int(np.sum(control_mask & ~true_mask)),
                        "n_missed": int(np.sum(~control_mask & true_mask)),
                        "qos_oracle_pct": float(oracle["kpi"]["qos_outage_pct"]),
                        "qos_detected_pct": float(detected["kpi"]["qos_outage_pct"]),
                        "qos_gap_pct": float(detected["kpi"]["qos_outage_pct"])
                        - float(oracle["kpi"]["qos_outage_pct"]),
                        "sinr_oracle_db": float(oracle["kpi"]["mean_sinr_db"]),
                        "sinr_detected_db": float(detected["kpi"]["mean_sinr_db"]),
                        "tp_oracle_mbps": float(oracle["kpi"]["throughput_mbps"]),
                        "tp_detected_mbps": float(detected["kpi"]["throughput_mbps"]),
                    }
                )
    return pd.DataFrame(rows)


# --------------------------------------------------------------- statistics
def _bootstrap_mean_ci(values: Sequence[float], n_boot: int = N_BOOTSTRAP, seed: int = BOOTSTRAP_SEED):
    """Percentile bootstrap CI of the mean (units resampled with replacement)."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(int(n_boot), arr.size))
    means = arr[idx].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(arr.mean()), float(low), float(high)


def _unit_means(raw: pd.DataFrame, method: str) -> pd.DataFrame:
    """Average across agent seeds within each (outage_type, layout, scenario)."""
    sub = raw[raw["method"] == method]
    return (
        sub.groupby(["outage_type", "layout_seed", "scenario"], as_index=False)["qos_outage_pct"]
        .mean()
    )


def paired_bootstrap_ci(
    ppo_raw: pd.DataFrame,
    hybrid_raw: pd.DataFrame,
    baseline_raw: pd.DataFrame,
    n_boot: int = N_BOOTSTRAP,
    baseline_methods: Sequence[str] = ("random_search_2000", "simulated_annealing_2000"),
    hybrid_total_budgets: Sequence[int] = HYBRID_TOTAL_BUDGETS,
) -> pd.DataFrame:
    """Paired bootstrap over (layout x scenario) against the 2000-eval references.

    Each unit is one (layout, scenario). The learned method's QoS is first
    averaged over the 5 agent seeds, then compared with the deterministic
    baseline value on the same unit. Confidence intervals resample units, so
    they describe uncertainty over network scenarios, not over training runs;
    the seed spread is reported separately as mean +/- std.
    """
    method_units: list[tuple[str, pd.DataFrame]] = []
    for method in PPO_METHODS:
        method_units.append((method, _unit_means(ppo_raw, method)))
    for total in hybrid_total_budgets:
        sub = hybrid_raw[
            (hybrid_raw["method"] == HYBRID_METHOD) & (hybrid_raw["budget"] == int(total))
        ]
        if not sub.empty:
            method_units.append((f"{HYBRID_METHOD}@{total}", _unit_means(sub, HYBRID_METHOD)))

    rows: list[dict[str, Any]] = []
    for method, units in method_units:
        baseline_units = (
            baseline_raw[["outage_type", "layout_seed", "scenario", "method", "qos_outage_pct"]]
            .rename(columns={"method": "method_ref", "qos_outage_pct": "qos_outage_pct_ref"})
        )
        merged = units.merge(
            baseline_units,
            on=["outage_type", "layout_seed", "scenario"],
            suffixes=("", "_ref"),
        )
        for ref_method in baseline_methods:
            for outage in ("cell", "site", "all"):
                part = merged if outage == "all" else merged[merged["outage_type"] == outage]
                ref = part[part["method_ref"] == ref_method]
                if ref.empty:
                    continue
                diff = ref["qos_outage_pct"].to_numpy() - ref["qos_outage_pct_ref"].to_numpy()
                mean, low, high = _bootstrap_mean_ci(diff, n_boot=n_boot)
                rows.append(
                    {
                        "method": method,
                        "comparator": ref_method,
                        "outage_type": outage,
                        "n_units": int(len(diff)),
                        "mean_diff_pp": round(mean, 3),
                        "ci95_low_pp": round(low, 3),
                        "ci95_high_pp": round(high, 3),
                        "n_bootstrap": int(n_boot),
                        "significant": int(low > 0.0 or high < 0.0),
                    }
                )
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figures
def _plot_comparison(comparison: pd.DataFrame, out_png: Path, scope_label: str) -> None:
    index = set(comparison["method"])
    methods = [m for m in ("no_action", "max_power", "greedy_tilt") if m in index]
    methods += sorted(m for m in index if m.startswith("random_search_"))
    methods += sorted(m for m in index if m.startswith("simulated_annealing_"))
    methods += [m for m in ("ppo_v3_last", "ppo_v3_best5") if m in index]
    methods += sorted(m for m in index if m.startswith("hybrid_"))

    colors = {
        "no_action": "#95a5a6",
        "max_power": "#e67e22",
        "greedy_tilt": "#f1c40f",
        "ppo_v3_last": "#7f8c8d",
        "ppo_v3_best5": "#0F4C81",
    }
    palette = ["#3498db", "#8e44ad", "#e74c3c", "#16a085"]
    for k, method in enumerate(methods):
        colors.setdefault(method, palette[k % len(palette)])

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    for ax, outage, title in zip(
        axes, ("cell", "site"), ("Single-cell outages", "Full-site outages")
    ):
        sub = comparison[comparison["outage_type"] == outage].set_index("method")
        present = [m for m in methods if m in sub.index]
        x = np.arange(len(present), dtype=float)
        vals = [float(sub.loc[m, "mean"]) for m in present]
        errs = [float(sub.loc[m, "std"]) for m in present]
        ax.bar(x, vals, yerr=errs, capsize=3, color=[colors[m] for m in present])
        for xi, v in zip(x, vals):
            ax.text(xi, v + 0.4, f"{v:.2f}", ha="center", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace("_", "\n") for m in present], fontsize=7.5, rotation=35, ha="right")
        ax.set_ylabel("QoS outage (%) ↓")
        ax.set_title(title, fontweight="bold")
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    fig.suptitle(f"{scope_label} — mean over layouts/scenarios", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def _plot_budget(budget_df: pd.DataFrame, out_png: Path, scope_label: str) -> None:
    colors = {
        "random_search": "#3498db",
        "simulated_annealing": "#8e44ad",
        HYBRID_METHOD: "#e74c3c",
    }
    labels = {
        "random_search": "Random search",
        "simulated_annealing": "Simulated annealing",
        HYBRID_METHOD: "PPO v3 + annealing (hybrid)",
    }
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))
    for ax, outage, title in zip(
        axes, ("cell", "site"), ("Single-cell outages", "Full-site outages")
    ):
        sub = budget_df[budget_df["outage_type"] == outage]
        for method in ("random_search", "simulated_annealing", HYBRID_METHOD):
            m = sub[sub["method"] == method]
            if m.empty:
                continue
            agg = m.groupby("budget", as_index=False)["qos_outage_pct"].mean()
            ax.plot(
                agg["budget"],
                agg["qos_outage_pct"],
                marker="s" if method == HYBRID_METHOD else "o",
                markersize=4,
                linewidth=1.8,
                color=colors[method],
                label=labels[method],
            )
        ppo = sub[(sub["method"] == "ppo_v3_best5") & (sub["budget"] == PPO_BUDGET)]
        if not ppo.empty:
            ax.scatter(
                [PPO_BUDGET],
                [float(ppo["qos_outage_pct"].mean())],
                marker="*",
                s=180,
                color="#2ecc71",
                edgecolor="black",
                zorder=5,
                label="PPO v3 best-of-5",
            )
        ax.set_xscale("log")
        ticks = sorted({int(b) for b in budget_df["budget"].unique() if b > 0})
        ax.set_xticks(ticks)
        ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
        ax.set_xlabel("Network evaluations (log scale)")
        ax.set_ylabel("QoS outage (%) ↓")
        ax.set_title(title, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8)
    fig.suptitle(f"{scope_label} — equal-budget comparison", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def _plot_closed_loop(closed_loop: pd.DataFrame, out_png: Path, scope_label: str) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    summary = (
        closed_loop.groupby("outage_type", as_index=False)[["qos_oracle_pct", "qos_detected_pct"]]
        .mean()
        .sort_values("outage_type")
    )
    x = np.arange(len(summary), dtype=float)
    width = 0.36
    ax.bar(x - width / 2, summary["qos_oracle_pct"], width, label="oracle mask", color="#0F4C81")
    ax.bar(x + width / 2, summary["qos_detected_pct"], width, label="detected mask", color="#e67e22")
    for xi, o, d in zip(x, summary["qos_oracle_pct"], summary["qos_detected_pct"]):
        ax.text(xi - width / 2, o + 0.3, f"{o:.2f}", ha="center", fontsize=8)
        ax.text(xi + width / 2, d + 0.3, f"{d:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([s.capitalize() for s in summary["outage_type"]])
    ax.set_ylabel("QoS outage (%) ↓")
    ax.set_title(f"Closed loop — {scope_label} (1.5 dB noise, 75% UEs)", fontweight="bold")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------- summary
def _summarize_units(raw: pd.DataFrame, methods: Sequence[str]) -> pd.DataFrame:
    """Mean +/- std over (layout x scenario) units for deterministic methods."""
    rows = []
    for method in methods:
        sub = raw[raw["method"] == method]
        for outage, grp in sub.groupby("outage_type"):
            rows.append(
                {
                    "method": method,
                    "outage_type": outage,
                    "mean": round(float(grp["qos_outage_pct"].mean()), 3),
                    "std": round(float(grp["qos_outage_pct"].std(ddof=1)), 3),
                    "n": int(len(grp)),
                    "statistic": "mean +/- std over layout x scenario",
                }
            )
    return pd.DataFrame(rows)


def _summarize_seeds(ppo_raw: pd.DataFrame) -> pd.DataFrame:
    summary = summarize_models(ppo_raw)
    rows = []
    for _, r in summary.iterrows():
        rows.append(
            {
                "method": r["method"],
                "outage_type": r["outage_type"],
                "mean": r["qos_outage_pct_mean"],
                "std": r["qos_outage_pct_std"],
                "n": int(r["n_agent_seeds"]),
                "statistic": "mean +/- std over 5 agent seeds",
                "mean_sinr_db": r["mean_sinr_db_mean"],
                "p05_sinr_db": r["p05_sinr_db_mean"],
                "throughput_mbps": r["throughput_mbps_mean"],
            }
        )
    return pd.DataFrame(rows)


def _summarize_hybrid(hybrid_raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (method, budget, outage), grp in hybrid_raw.groupby(
        ["method", "budget", "outage_type"]
    ):
        per_seed = grp.groupby("agent_seed")["qos_outage_pct"].mean()
        rows.append(
            {
                "method": method,
                "budget": int(budget),
                "outage_type": outage,
                "mean": round(float(per_seed.mean()), 3),
                "std": round(float(per_seed.std(ddof=1)), 3),
                "n": int(per_seed.size),
                "statistic": "mean +/- std over 5 agent seeds",
            }
        )
    return pd.DataFrame(rows)


def _write_md(df: pd.DataFrame, path: Path) -> None:
    path.write_text(df.to_markdown(index=False) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------- main
def run_final_evaluation(
    tables_dir: Path = TABLES_DIR,
    figures_dir: Path = FIGURES_DIR,
    layout_seeds: Sequence[int] = GAIN_BANK_TEST_SEEDS,
    force: bool = False,
    force_reason: str | None = None,
    n_boot: int = N_BOOTSTRAP,
    dry_run: bool = False,
    budgets: Sequence[int] = CLASSICAL_BUDGETS,
    random_budget: int = RANDOM_BUDGET,
    sa_budget: int = SA_BUDGET,
    extra_budgets: Sequence[int] = EXTRA_BUDGETS,
    closed_loop_noise_db: float = CLOSED_LOOP_NOISE_DB,
    closed_loop_ue_fraction: float = CLOSED_LOOP_UE_FRACTION,
) -> dict[str, Any]:
    """Run the complete Phase R evaluation and write the artifacts.

    With ``dry_run=True`` the same code runs on validation layouts with the
    supplied small budgets, writes ``dryrun_*`` files under the given (usually
    temporary) directory, and refuses test layouts outright.
    """
    if dry_run:
        layout_seeds = validate_dry_run_layouts(layout_seeds)
        prefix = "dryrun_"
        scope_label = f"DRY RUN (validation layouts {', '.join(str(s) for s in layout_seeds)})"
    else:
        layout_seeds = validate_test_layouts(layout_seeds)
        prefix = "final_"
        scope_label = "Final test evaluation — layouts 201-203"

    hybrid_total_budgets = tuple(PPO_BUDGET + int(b) for b in extra_budgets)
    tables_dir = Path(tables_dir)
    figures_dir = Path(figures_dir)
    paths = output_paths(tables_dir, figures_dir, prefix=prefix)
    guard_outputs(paths, force=force, force_reason=force_reason)

    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    model_paths = {int(s): MODELS_DIR / f"ppo_v3_seed{s}.zip" for s in SEEDS}
    missing = [str(p) for p in model_paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"missing frozen PPO v3 models: {missing}")
    models = {s: PPO.load(p, device="cpu") for s, p in model_paths.items()}

    detector = joblib.load(MODELS_DIR / "fault_detector_v3.pkl")

    print(f"[{'dryrun' if dry_run else 'final'}] classical baselines ...", flush=True)
    baseline_raw, classical_curve = _evaluate_classical(
        layout_seeds,
        budgets=budgets,
        random_budget=random_budget,
        sa_budget=sa_budget,
    )

    print(f"[{'dryrun' if dry_run else 'final'}] frozen PPO v3 (last and best-of-5) ...", flush=True)
    ppo_raw = evaluate_models_on_split(models, split_seeds=layout_seeds, reward="b")

    print(f"[{'dryrun' if dry_run else 'final'}] hybrid PPO + annealing ...", flush=True)
    hybrid_raw = run_hybrid_curve(
        models,
        split_seeds=layout_seeds,
        extra_budgets=tuple(int(b) for b in extra_budgets),
        reward="b",
        out_csv=tables_dir / f"{prefix}hybrid.csv",
        force=True,  # already guarded above
    )

    print(f"[{'dryrun' if dry_run else 'final'}] closed loop ...", flush=True)
    closed_loop_raw = _closed_loop_rows(
        detector,
        models,
        layout_seeds,
        noise_db=closed_loop_noise_db,
        ue_fraction=closed_loop_ue_fraction,
    )

    print(f"[{'dryrun' if dry_run else 'final'}] stress axis (frozen models) ...", flush=True)
    stress_raw = run_stress_tests(
        models,
        detector,
        split_seeds=layout_seeds,
        reward="b",
        out_csv=tables_dir / f"{prefix}stress.csv",
        force=True,  # already guarded above
        allow_test_seeds=not dry_run,
    )

    rs_name = f"random_search_{int(random_budget)}"
    sa_name = f"simulated_annealing_{int(sa_budget)}"

    print(f"[{'dryrun' if dry_run else 'final'}] paired bootstrap ...", flush=True)
    bootstrap = paired_bootstrap_ci(
        ppo_raw,
        hybrid_raw,
        baseline_raw,
        n_boot=int(n_boot),
        baseline_methods=(rs_name, sa_name),
        hybrid_total_budgets=hybrid_total_budgets,
    )

    # ------------------------------------------------------------- write tables
    baseline_raw.to_csv(tables_dir / f"{prefix}baselines.csv", index=False, encoding="utf-8")
    baseline_summary = _summarize_units(
        baseline_raw,
        ("no_action", "max_power", "greedy_tilt", rs_name, sa_name),
    )
    _write_md(baseline_summary, tables_dir / f"{prefix}baselines.md")

    ppo_raw.to_csv(tables_dir / f"{prefix}ppo_raw.csv", index=False, encoding="utf-8")
    ppo_summary = _summarize_seeds(ppo_raw)
    ppo_summary.to_csv(tables_dir / f"{prefix}ppo.csv", index=False, encoding="utf-8")
    _write_md(ppo_summary, tables_dir / f"{prefix}ppo.md")

    hybrid_summary = _summarize_hybrid(hybrid_raw)
    _write_md(hybrid_summary, tables_dir / f"{prefix}hybrid.md")

    budget_df = pd.concat(
        [
            classical_curve,
            ppo_raw.assign(budget=PPO_BUDGET),
            hybrid_raw[hybrid_raw["method"] == HYBRID_METHOD],
        ],
        ignore_index=True,
    )
    budget_df.to_csv(tables_dir / f"{prefix}budget.csv", index=False, encoding="utf-8")
    budget_summary = (
        budget_df.groupby(["outage_type", "method", "budget"], as_index=False)["qos_outage_pct"]
        .mean()
        .round(3)
        .sort_values(["outage_type", "budget"])
    )
    _write_md(budget_summary, tables_dir / f"{prefix}budget.md")

    closed_loop_raw.to_csv(tables_dir / f"{prefix}closed_loop.csv", index=False, encoding="utf-8")
    per_seed_closed = (
        closed_loop_raw.groupby(["outage_type", "agent_seed"], as_index=False)[
            ["qos_oracle_pct", "qos_detected_pct", "qos_gap_pct", "mask_exact", "control_mask_exact"]
        ]
        .mean()
    )
    closed_summary = (
        per_seed_closed.groupby("outage_type", as_index=False)
        .agg(
            qos_oracle_mean=("qos_oracle_pct", "mean"),
            qos_oracle_std=("qos_oracle_pct", "std"),
            qos_detected_mean=("qos_detected_pct", "mean"),
            qos_detected_std=("qos_detected_pct", "std"),
            qos_gap_mean=("qos_gap_pct", "mean"),
            qos_gap_std=("qos_gap_pct", "std"),
            mask_exact_pct=("mask_exact", lambda s: 100.0 * float(s.mean())),
            control_exact_pct=("control_mask_exact", lambda s: 100.0 * float(s.mean())),
        )
        .round(3)
    )
    _write_md(closed_summary, tables_dir / f"{prefix}closed_loop.md")

    bootstrap.to_csv(tables_dir / f"{prefix}bootstrap.csv", index=False, encoding="utf-8")
    _write_md(bootstrap, tables_dir / f"{prefix}bootstrap.md")

    # Combined comparison used by the figure and by the report.
    hybrid_label = f"{HYBRID_METHOD}_{max(hybrid_total_budgets)}"
    comparison = pd.concat(
        [
            baseline_summary[baseline_summary["outage_type"].isin(("cell", "site"))],
            ppo_summary[ppo_summary["outage_type"].isin(("cell", "site"))][
                ["method", "outage_type", "mean", "std", "n", "statistic"]
            ],
            hybrid_summary[
                (hybrid_summary["method"] == HYBRID_METHOD)
                & (hybrid_summary["budget"] == max(hybrid_total_budgets))
            ]
            .assign(method=hybrid_label)[
                ["method", "outage_type", "mean", "std", "n", "statistic"]
            ],
        ],
        ignore_index=True,
    )
    comparison.to_csv(tables_dir / f"{prefix}comparison.csv", index=False, encoding="utf-8")
    _write_md(comparison, tables_dir / f"{prefix}comparison.md")

    # ------------------------------------------------------------- write figures
    _plot_comparison(comparison, figures_dir / f"{prefix}comparison.png", scope_label)
    _plot_budget(budget_df, figures_dir / f"{prefix}budget.png", scope_label)
    _plot_closed_loop(
        closed_loop_raw, figures_dir / f"{prefix}closed_loop.png", scope_label
    )
    plot_stress(
        _stress_summary(stress_raw),
        figures_dir / f"{prefix}stress.png",
        title=f"{scope_label} — stress tests",
    )

    # ---------------------------------------------------------------- manifest
    manifest = {
        "phase": "R dry run" if dry_run else "R final test evaluation",
        "dry_run": bool(dry_run),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_layouts": [int(s) for s in layout_seeds],
        "test_layouts": None if dry_run else [int(s) for s in layout_seeds],
        "agent_seeds": [int(s) for s in SEEDS],
        "reward": "b",
        "random_budget": int(random_budget),
        "sa_budget": int(sa_budget),
        "classical_budgets": [int(b) for b in budgets],
        "hybrid_total_budgets": [int(b) for b in hybrid_total_budgets],
        "closed_loop": {
            "noise_db": float(closed_loop_noise_db),
            "ue_fraction": float(closed_loop_ue_fraction),
        },
        "n_bootstrap": int(n_boot),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "force": bool(force),
        "force_reason": force_reason,
        "model_sha256": {p.name: _sha256(p) for p in model_paths.values()},
        "detector_sha256": _sha256(MODELS_DIR / "fault_detector_v3.pkl"),
        "row_counts": {
            "baselines": int(len(baseline_raw)),
            "ppo": int(len(ppo_raw)),
            "hybrid": int(len(hybrid_raw)),
            "closed_loop": int(len(closed_loop_raw)),
            "stress": int(len(stress_raw)),
            "bootstrap": int(len(bootstrap)),
        },
        "outputs": [str(p) for p in paths],
    }
    (tables_dir / f"{prefix}manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    if not dry_run:
        run_dir = RUNS_DIR / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_final_test"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )

    print(f"[{'dryrun' if dry_run else 'final'}] done", flush=True)
    return manifest


def _stress_summary(raw: pd.DataFrame) -> pd.DataFrame:
    from son.stress_v3 import _summarize

    return _summarize(raw)


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase R final test evaluation (run once).")
    parser.add_argument("--tables-dir", type=Path, default=TABLES_DIR)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--n-boot", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--force-reason", type=str, default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Exercise all code paths on validation layouts 401-403 with tiny budgets.",
    )
    parser.add_argument("--dry-run-seeds", type=int, nargs="+", default=list(DRY_RUN_SEEDS))
    parser.add_argument("--dry-run-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.dry_run:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = args.dry_run_dir or (RUNS_DIR / f"{stamp}_dry_run_phase_r")
        base = Path(base)
        tables_dir = base / "tables"
        figures_dir = base / "figures"
        print(f"[dryrun] writing to {base}", flush=True)
        manifest = run_final_evaluation(
            tables_dir=tables_dir,
            figures_dir=figures_dir,
            layout_seeds=args.dry_run_seeds,
            n_boot=DRY_RUN_N_BOOTSTRAP,
            dry_run=True,
            budgets=DRY_RUN_BUDGETS,
            random_budget=DRY_RUN_RANDOM_BUDGET,
            sa_budget=DRY_RUN_SA_BUDGET,
            extra_budgets=DRY_RUN_EXTRA_BUDGETS,
        )
        print(json.dumps(manifest["row_counts"], indent=2))
        print(f"[dryrun] artifacts under {base}", flush=True)
        return 0

    try:
        manifest = run_final_evaluation(
            tables_dir=args.tables_dir,
            figures_dir=args.figures_dir,
            force=args.force,
            force_reason=args.force_reason,
            n_boot=args.n_boot,
        )
    except (FileExistsError, ValueError) as exc:
        print(f"REFUSED: {exc}")
        return 2
    print(json.dumps(manifest["row_counts"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
