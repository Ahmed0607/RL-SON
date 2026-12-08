"""Phase P: stress tests for the frozen PPO v3 agents (no retraining).

Axes (all on validation layouts 401-403):
1. double-cell outages (all 36 unordered pairs);
2. UE density: fixed random 50% and 75% subsets of each layout's UEs;
3. start configuration: 10 deg / 43 dBm (8 deg is not in the tilt set, 10 deg
   is the nearest level; 43 dBm is an available power level);
4. detector noise: 0, 1.5 and 3 dB feeding the closed loop control mask.

The in-distribution reference is the same episode protocol on the standard
cell/site scenarios with the default 10 deg / 40 dBm start and the oracle mask.
Baselines (no action, max power) are re-measured under the same axis.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from son.baselines import build_outage_scenarios
from son.closed_loop_v3 import _default_kpi, _noisy_kpi
from son.config import (
    DATA_DIR,
    DEFAULT_POWER_DBM,
    DEFAULT_TILT_DEG,
    FAILED_POWER_DBM,
    FIGURES_DIR,
    MODELS_DIR,
    NUM_CELLS,
    POWER_MAX_DBM,
    SEEDS,
    TABLES_DIR,
    VAL_SEEDS,
    assert_no_test_seeds,
)
from son.detector_v3 import control_mask_v3, predict_statuses_v3
from son.evaluate_v3_rl import METRIC_COLS, rollout_v3
from son.gain_bank import load_gain_bank
from son.kpi import compute_kpis, mix_gain_bank

NOISE_LEVELS = (0.0, 1.5, 3.0)
DENSITIES = (0.5, 0.75)
START_TILT_DEG = 10.0  # nearest action level to the requested 8 deg
START_POWER_DBM = 43.0
STRESS_METRICS = [c for c in METRIC_COLS if c != "rlf_pct"]
PLOT_ORDER = ["in_distribution", "ue_density", "start_config", "detector_noise", "double_outage"]
PLOT_LABELS = {
    ("in_distribution", "default"): "in-distribution",
    ("ue_density", "50pct"): "UE 50%",
    ("ue_density", "75pct"): "UE 75%",
    ("start_config", "10deg_43dBm"): "start 43 dBm",
    ("detector_noise", "0dB"): "noise 0 dB",
    ("detector_noise", "1.5dB"): "noise 1.5 dB",
    ("detector_noise", "3dB"): "noise 3 dB",
    ("double_outage", "all_36_pairs"): "all 36 pairs",
}


def _ue_subset(layout_seed: int, fraction: float) -> np.ndarray:
    bank, _ = load_gain_bank(DATA_DIR / f"gain_bank_seed{layout_seed}.npz")
    n_ues = next(iter(bank.values())).shape[0]
    rng = np.random.default_rng(5000 + int(layout_seed) + int(round(fraction * 100)))
    n_keep = max(int(round(fraction * n_ues)), 1)
    return np.sort(rng.choice(n_ues, size=n_keep, replace=False))


def _baseline_kpi(
    bank: Mapping[float, np.ndarray],
    mask: np.ndarray,
    mode: str,
    ue_indices: np.ndarray | None = None,
    start_power_dbm: float = DEFAULT_POWER_DBM,
) -> dict[str, Any]:
    tilts = np.full(NUM_CELLS, DEFAULT_TILT_DEG, dtype=np.float32)
    power = POWER_MAX_DBM if mode == "max_power" else start_power_dbm
    powers = np.full(NUM_CELLS, power, dtype=np.float32)
    powers[mask] = FAILED_POWER_DBM
    gains = mix_gain_bank(bank, tilts)
    if ue_indices is not None:
        gains = gains[ue_indices]
    return compute_kpis(gains, tilts, powers)


def _row(
    *,
    stress: str,
    setting: str,
    outage_type: str,
    scenario: str,
    layout_seed: int,
    method: str,
    kpi: dict[str, Any],
    agent_seed: int | None = None,
    noise_db: float = 0.0,
    ue_fraction: float = 1.0,
    start_tilt_deg: float = DEFAULT_TILT_DEG,
    start_power_dbm: float = DEFAULT_POWER_DBM,
) -> dict[str, Any]:
    row = {
        "stress": stress,
        "setting": setting,
        "outage_type": outage_type,
        "scenario": scenario,
        "layout_seed": int(layout_seed),
        "agent_seed": -1 if agent_seed is None else int(agent_seed),
        "method": method,
        "noise_db": float(noise_db),
        "ue_fraction": float(ue_fraction),
        "start_tilt_deg": float(start_tilt_deg),
        "start_power_dbm": float(start_power_dbm),
    }
    for col in STRESS_METRICS:
        row[col] = float(kpi[col])
    return row


class _Recorder:
    """Append PPO and baseline rows with identical metadata."""

    def __init__(self, models: Mapping[int, Any], reward: str):
        self.models = models
        self.reward = reward
        self.rows: list[dict[str, Any]] = []

    def add(
        self,
        *,
        stress: str,
        setting: str,
        outage_type: str,
        scenario: str,
        layout_seed: int,
        bank: Mapping[float, np.ndarray],
        mask: np.ndarray,
        noise_db: float = 0.0,
        ue_fraction: float = 1.0,
        ue_indices: np.ndarray | None = None,
        start_tilt_deg: float = DEFAULT_TILT_DEG,
        start_power_dbm: float = DEFAULT_POWER_DBM,
        physical_failed_mask: np.ndarray | None = None,
        baselines: bool = True,
    ) -> None:
        meta = dict(
            stress=stress,
            setting=setting,
            outage_type=outage_type,
            scenario=scenario,
            layout_seed=layout_seed,
            noise_db=noise_db,
            ue_fraction=0.0 if ue_indices is not None else ue_fraction,
            start_tilt_deg=start_tilt_deg,
            start_power_dbm=start_power_dbm,
        )
        for agent_seed, model in self.models.items():
            _, best = rollout_v3(
                model,
                bank,
                mask,
                reward=self.reward,
                start_tilt_deg=start_tilt_deg,
                start_power_dbm=start_power_dbm,
                ue_indices=ue_indices,
                physical_failed_mask=physical_failed_mask,
            )
            self.rows.append(
                _row(method="ppo_v3_best5", kpi=best["kpi"], agent_seed=agent_seed, **meta)
            )
        if not baselines:
            return
        for mode in ("no_action", "max_power"):
            kpi = _baseline_kpi(
                bank,
                mask,
                mode,
                ue_indices=ue_indices,
                start_power_dbm=start_power_dbm,
            )
            self.rows.append(_row(method=mode, kpi=kpi, **meta))


def run_stress_tests(
    models: Mapping[int, Any],
    detector: Mapping[str, Any] | None = None,
    split_seeds: Sequence[int] = VAL_SEEDS,
    reward: str = "b",
    out_csv=None,
    force: bool = False,
    allow_test_seeds: bool = False,
) -> pd.DataFrame:
    """Run all stress axes and write the raw + summary tables.

    ``allow_test_seeds`` exists only for the single Phase R final run
    (:mod:`son.evaluate_final`); every development call keeps the default
    guard and therefore cannot touch layouts 201-203.
    """
    split_seeds = tuple(int(s) for s in split_seeds)
    if not allow_test_seeds:
        assert_no_test_seeds(split_seeds)
    out_csv = out_csv or (TABLES_DIR / "stress_val.csv")
    raw_csv = out_csv.with_name(out_csv.stem + "_raw.csv")
    if out_csv.exists() and not force:
        print(f"Skipping stress tests (exists): {out_csv}")
        return pd.read_csv(out_csv)

    scenarios = build_outage_scenarios()
    pairs = list(itertools.combinations(range(NUM_CELLS), 2))
    rec = _Recorder(models, reward)

    for layout_seed in split_seeds:
        bank, _ = load_gain_bank(DATA_DIR / f"gain_bank_seed{layout_seed}.npz")
        healthy_kpi = _default_kpi(bank)

        # 1) in-distribution reference and detector-noise closed loop
        noise_ue_idx = _ue_subset(layout_seed, 0.75)
        for outage_type, scenario, mask in scenarios:
            rec.add(
                stress="in_distribution",
                setting="default",
                outage_type=outage_type,
                scenario=scenario,
                layout_seed=layout_seed,
                bank=bank,
                mask=mask,
            )
            if detector is None:
                continue
            for noise_db in NOISE_LEVELS:
                rng = np.random.default_rng(9000 + int(noise_db * 10) + layout_seed)
                kpi_noisy = _noisy_kpi(bank, mask, noise_db, rng, ue_indices=noise_ue_idx)
                statuses, _ = predict_statuses_v3(
                    detector, kpi_noisy, baseline_kpi=healthy_kpi
                )
                rec.add(
                    stress="detector_noise",
                    setting=f"{noise_db:g}dB",
                    outage_type=outage_type,
                    scenario=scenario,
                    layout_seed=layout_seed,
                    bank=bank,
                    mask=control_mask_v3(statuses),
                    noise_db=noise_db,
                    ue_fraction=0.75,
                    ue_indices=noise_ue_idx,
                    physical_failed_mask=mask,
                )

        # 2) UE density: fixed subset per layout and fraction
        for fraction in DENSITIES:
            ue_idx = _ue_subset(layout_seed, fraction)
            for outage_type, scenario, mask in scenarios:
                rec.add(
                    stress="ue_density",
                    setting=f"{int(fraction * 100)}pct",
                    outage_type=outage_type,
                    scenario=scenario,
                    layout_seed=layout_seed,
                    bank=bank,
                    mask=mask,
                    ue_fraction=fraction,
                    ue_indices=ue_idx,
                )

        # 3) different start configuration
        for outage_type, scenario, mask in scenarios:
            rec.add(
                stress="start_config",
                setting="10deg_43dBm",
                outage_type=outage_type,
                scenario=scenario,
                layout_seed=layout_seed,
                bank=bank,
                mask=mask,
                start_tilt_deg=START_TILT_DEG,
                start_power_dbm=START_POWER_DBM,
            )

        # 4) double-cell outages (all 36 pairs)
        for pair in pairs:
            mask = np.zeros(NUM_CELLS, dtype=bool)
            mask[list(pair)] = True
            rec.add(
                stress="double_outage",
                setting="all_36_pairs",
                outage_type="double",
                scenario=f"double_{pair[0]}_{pair[1]}",
                layout_seed=layout_seed,
                bank=bank,
                mask=mask,
            )

    raw = pd.DataFrame(rec.rows)
    raw_csv.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(raw_csv, index=False, encoding="utf-8")

    summary = _summarize(raw)
    summary.to_csv(out_csv, index=False, encoding="utf-8")
    out_csv.with_suffix(".md").write_text(summary.to_markdown(index=False) + "\n", encoding="utf-8")
    print(summary.to_markdown(index=False))
    print(f"\nSaved {raw_csv} and {out_csv}")
    return raw


def _summarize(raw: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        raw.groupby(["stress", "setting", "outage_type", "method"], as_index=False)
        .agg(
            n=("qos_outage_pct", "size"),
            qos_mean=("qos_outage_pct", "mean"),
            qos_std=("qos_outage_pct", "std"),
            sinr_mean=("mean_sinr_db", "mean"),
            p05_mean=("p05_sinr_db", "mean"),
            tp_mean=("throughput_mbps", "mean"),
        )
        .round(3)
    )
    ref = (
        grouped[grouped["stress"] == "in_distribution"]
        .set_index(["outage_type", "method"])["qos_mean"]
        .to_dict()
    )
    grouped["qos_delta_vs_in_distribution"] = [
        round(qos - ref[(ot, method)], 3) if (ot, method) in ref else np.nan
        for ot, method, qos in zip(
            grouped["outage_type"], grouped["method"], grouped["qos_mean"]
        )
    ]
    no_action = (
        grouped[grouped["method"] == "no_action"]
        .set_index(["stress", "setting", "outage_type"])["qos_mean"]
        .to_dict()
    )
    grouped["qos_gain_vs_no_action"] = [
        round(no_action[(s, setting, ot)] - qos, 3)
        if (s, setting, ot) in no_action
        else np.nan
        for s, setting, ot, qos in zip(
            grouped["stress"], grouped["setting"], grouped["outage_type"], grouped["qos_mean"]
        )
    ]
    return grouped.sort_values(["stress", "setting", "outage_type", "method"]).reset_index(drop=True)


def plot_stress(
    summary: pd.DataFrame,
    out_png=None,
    title: str = "PPO v3 stress tests on validation layouts 401-403",
) -> None:
    out_png = out_png or (FIGURES_DIR / "stress_val.png")
    colors = {"ppo_v3_best5": "#0F4C81", "no_action": "#95a5a6", "max_power": "#e67e22"}
    labels = {"ppo_v3_best5": "PPO v3 best-of-5", "no_action": "No action", "max_power": "Max power"}

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))
    panels = [("cell", "Cell outages"), ("site", "Site outages"), ("double", "Double-cell outages")]
    for ax, (ot, title) in zip(axes, panels):
        sub = summary[summary["outage_type"] == ot]
        keys = [
            (stress, setting)
            for stress in PLOT_ORDER
            for setting in sub[sub["stress"] == stress]["setting"].unique()
            if (stress, setting) in PLOT_LABELS
        ]
        x = np.arange(len(keys))
        width = 0.26
        for k, method in enumerate(("ppo_v3_best5", "no_action", "max_power")):
            vals = []
            for stress, setting in keys:
                row = sub[
                    (sub["stress"] == stress)
                    & (sub["setting"] == setting)
                    & (sub["method"] == method)
                ]
                vals.append(float(row["qos_mean"].iloc[0]) if len(row) else np.nan)
            ax.bar(x + (k - 1) * width, vals, width, label=labels[method], color=colors[method])
        ax.set_xticks(x)
        ax.set_xticklabels([PLOT_LABELS[k] for k in keys], rotation=30, ha="right", fontsize=8)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("QoS outage (%)")
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle(title, fontweight="bold")
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"Saved {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase P stress tests for PPO v3 (validation).")
    parser.add_argument("--reward", default="b")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    models = {
        s: PPO.load(MODELS_DIR / f"ppo_v3_seed{s}.zip", device="cpu")
        for s in SEEDS
        if (MODELS_DIR / f"ppo_v3_seed{s}.zip").exists()
    }
    if not models:
        raise FileNotFoundError("No models/ppo_v3_seed*.zip found; train PPO v3 first.")
    detector = joblib.load(MODELS_DIR / "fault_detector_v3.pkl")
    raw = run_stress_tests(models, detector, reward=args.reward, out_csv=args.out, force=args.force)
    plot_stress(_summarize(raw))


if __name__ == "__main__":
    main()
