"""Closed-loop phase O: detector v3 -> PPO v3, oracle mask vs detected mask (validation).

The true outage stays physical: even when the detector misses a failed cell, its
power remains -100 dBm. The detector only changes the *control* mask that the
PPO policy sees and uses to decide which cells not to command.
"""

from __future__ import annotations

import argparse
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from son.baselines import build_outage_scenarios
from son.config import (
    DATA_DIR,
    DEFAULT_POWER_DBM,
    DEFAULT_TILT_DEG,
    FAILED_POWER_DBM,
    MODELS_DIR,
    NUM_CELLS,
    TABLES_DIR,
    VAL_SEEDS,
)
from son.detector_v3 import control_mask_v3, predict_statuses_v3
from son.evaluate_v3_rl import rollout_v3
from son.gain_bank import load_gain_bank
from son.kpi import compute_kpis, mix_gain_bank


def _default_kpi(
    gain_bank: Mapping[float, np.ndarray],
    true_mask: np.ndarray | None = None,
    ue_indices: np.ndarray | None = None,
) -> dict[str, Any]:
    tilts = np.full(NUM_CELLS, DEFAULT_TILT_DEG, dtype=np.float32)
    powers = np.full(NUM_CELLS, DEFAULT_POWER_DBM, dtype=np.float32)
    if true_mask is not None:
        powers[true_mask] = FAILED_POWER_DBM
    gains = mix_gain_bank(gain_bank, tilts)
    if ue_indices is not None:
        gains = gains[ue_indices]
    return compute_kpis(gains, tilts, powers)


def _noisy_kpi(
    gain_bank: Mapping[float, np.ndarray],
    true_mask: np.ndarray,
    noise_db: float,
    rng: np.random.Generator,
    ue_indices: np.ndarray | None = None,
) -> dict[str, Any]:
    kpi = _default_kpi(gain_bank, true_mask, ue_indices=ue_indices)
    if noise_db > 0:
        kpi = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in kpi.items()}
        kpi["cell_mean_rsrp_dbm"] = np.asarray(kpi["cell_mean_rsrp_dbm"], dtype=np.float32) + rng.normal(
            0.0, noise_db, size=NUM_CELLS
        ).astype(np.float32)
        kpi["cell_mean_sinr_db"] = np.asarray(kpi["cell_mean_sinr_db"], dtype=np.float32) + rng.normal(
            0.0, noise_db, size=NUM_CELLS
        ).astype(np.float32)
    return kpi


def evaluate_closed_loop_v3(
    detector_bundle: dict[str, Any],
    ppo_models: Mapping[int, Any],
    val_seeds: Sequence[int] = VAL_SEEDS,
    noise_db: float = 1.5,
    reward: str = "b",
    out_csv=None,
    force: bool = False,
) -> pd.DataFrame:
    out_csv = out_csv or (TABLES_DIR / "closed_loop_v3_val.csv")
    if out_csv.exists() and not force:
        print(f"Skipping closed-loop v3 evaluation (exists): {out_csv}")
        return pd.read_csv(out_csv)

    scenarios = build_outage_scenarios()
    rng = np.random.default_rng(31415)
    rows: list[dict[str, Any]] = []

    for layout_seed in val_seeds:
        bank, _ = load_gain_bank(DATA_DIR / f"gain_bank_seed{layout_seed}.npz")
        healthy_kpi = _default_kpi(bank)
        for outage_type, scenario_name, true_mask in scenarios:
            kpi_noisy = _noisy_kpi(bank, true_mask, noise_db, rng)
            statuses, pred_mask = predict_statuses_v3(
                detector_bundle, kpi_noisy, baseline_kpi=healthy_kpi
            )
            # The controller must not command failed or partially degraded cells.
            control_mask = control_mask_v3(statuses)
            for agent_seed, model in ppo_models.items():
                _, oracle = rollout_v3(
                    model, bank, true_mask, reward=reward, physical_failed_mask=true_mask
                )
                _, detected = rollout_v3(
                    model, bank, control_mask, reward=reward, physical_failed_mask=true_mask
                )
                _, strict = rollout_v3(
                    model, bank, pred_mask, reward=reward, physical_failed_mask=true_mask
                )
                rows.append(
                    {
                        "layout_seed": int(layout_seed),
                        "outage_type": outage_type,
                        "scenario": scenario_name,
                        "agent_seed": int(agent_seed),
                        "mask_exact": int(np.array_equal(pred_mask, true_mask)),
                        "control_mask_exact": int(np.array_equal(control_mask, true_mask)),
                        "n_false_alarms": int(np.sum(control_mask & ~true_mask)),
                        "n_missed": int(np.sum(~control_mask & true_mask)),
                        "qos_oracle_pct": float(oracle["kpi"]["qos_outage_pct"]),
                        "qos_detected_pct": float(detected["kpi"]["qos_outage_pct"]),
                        "qos_strict_pct": float(strict["kpi"]["qos_outage_pct"]),
                        "sinr_oracle_db": float(oracle["kpi"]["mean_sinr_db"]),
                        "sinr_detected_db": float(detected["kpi"]["mean_sinr_db"]),
                        "sinr_strict_db": float(strict["kpi"]["mean_sinr_db"]),
                        "tp_oracle_mbps": float(oracle["kpi"]["throughput_mbps"]),
                        "tp_detected_mbps": float(detected["kpi"]["throughput_mbps"]),
                        "tp_strict_mbps": float(strict["kpi"]["throughput_mbps"]),
                    }
                )

    raw = pd.DataFrame(rows)
    raw["qos_gap_pct"] = raw["qos_detected_pct"] - raw["qos_oracle_pct"]
    raw["qos_gap_strict_pct"] = raw["qos_strict_pct"] - raw["qos_oracle_pct"]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(out_csv, index=False, encoding="utf-8")

    summary = (
        raw.groupby("outage_type", as_index=False)
        .agg(
            mask_exact_pct=("mask_exact", lambda s: round(float(s.mean()) * 100.0, 2)),
            control_exact_pct=("control_mask_exact", lambda s: round(float(s.mean()) * 100.0, 2)),
            qos_oracle_pct=("qos_oracle_pct", lambda s: round(float(s.mean()), 3)),
            qos_detected_pct=("qos_detected_pct", lambda s: round(float(s.mean()), 3)),
            qos_gap_pct=("qos_gap_pct", lambda s: round(float(s.mean()), 3)),
            qos_strict_pct=("qos_strict_pct", lambda s: round(float(s.mean()), 3)),
            qos_gap_strict_pct=("qos_gap_strict_pct", lambda s: round(float(s.mean()), 3)),
            sinr_oracle_db=("sinr_oracle_db", lambda s: round(float(s.mean()), 3)),
            sinr_detected_db=("sinr_detected_db", lambda s: round(float(s.mean()), 3)),
            sinr_strict_db=("sinr_strict_db", lambda s: round(float(s.mean()), 3)),
        )
        .sort_values("outage_type")
    )
    md_path = out_csv.with_suffix(".md")
    md_path.write_text(summary.to_markdown(index=False) + "\n", encoding="utf-8")
    print(summary.to_markdown(index=False))
    print(f"\nSaved {out_csv} and {md_path}")
    return raw


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-loop detector v3 -> PPO v3 (validation).")
    parser.add_argument("--noise-db", type=float, default=1.5)
    parser.add_argument("--reward", default="b")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    import joblib
    from stable_baselines3 import PPO

    from son.config import SEEDS

    detector = joblib.load(MODELS_DIR / "fault_detector_v3.pkl")
    models = {
        s: PPO.load(MODELS_DIR / f"ppo_v3_seed{s}.zip", device="cpu")
        for s in SEEDS
        if (MODELS_DIR / f"ppo_v3_seed{s}.zip").exists()
    }
    if not models:
        raise FileNotFoundError("No models/ppo_v3_seed*.zip found; train PPO v3 first.")
    evaluate_closed_loop_v3(
        detector, models, noise_db=args.noise_db, reward=args.reward, force=args.force
    )


if __name__ == "__main__":
    main()
