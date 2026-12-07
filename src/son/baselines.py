"""Baseline compensation policies evaluated on held-out gain banks."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from son.config import (
    CELL_NAMES,
    DATA_DIR,
    DEFAULT_POWER_DBM,
    DEFAULT_TILT_DEG,
    FAILED_POWER_DBM,
    GAIN_BANK_TEST_SEEDS,
    NUM_CELLS,
    POWER_MAX_DBM,
    POWER_MIN_DBM,
    SECTORS_PER_SITE,
    SITES,
    TABLES_DIR,
    TILT_LEVELS,
)
from son.gain_bank import load_gain_bank
from son.kpi import compute_kpis, mix_gain_bank


def eval_no_action(gain_bank: Mapping[float, np.ndarray], failed_mask: np.ndarray) -> dict:
    tilts = np.full(NUM_CELLS, DEFAULT_TILT_DEG, dtype=np.float32)
    powers = np.full(NUM_CELLS, DEFAULT_POWER_DBM, dtype=np.float32)
    powers[failed_mask] = FAILED_POWER_DBM
    return compute_kpis(mix_gain_bank(gain_bank, tilts), tilts, powers)


def eval_max_power(gain_bank: Mapping[float, np.ndarray], failed_mask: np.ndarray) -> dict:
    tilts = np.full(NUM_CELLS, DEFAULT_TILT_DEG, dtype=np.float32)
    powers = np.full(NUM_CELLS, POWER_MAX_DBM, dtype=np.float32)
    powers[failed_mask] = FAILED_POWER_DBM
    return compute_kpis(mix_gain_bank(gain_bank, tilts), tilts, powers)


def eval_greedy_tilt(
    gain_bank: Mapping[float, np.ndarray],
    failed_mask: np.ndarray,
    power_dbm: float = DEFAULT_POWER_DBM,
    passes: int = 2,
) -> dict:
    """Coordinate descent over TILT_LEVELS for all healthy cells."""
    tilts = np.full(NUM_CELLS, DEFAULT_TILT_DEG, dtype=np.float32)
    powers = np.full(NUM_CELLS, power_dbm, dtype=np.float32)
    powers[failed_mask] = FAILED_POWER_DBM

    best_kpi = compute_kpis(mix_gain_bank(gain_bank, tilts), tilts, powers)
    best_score = (best_kpi["qos_outage_pct"], -best_kpi["mean_sinr_db"])

    for _ in range(passes):
        for j in range(NUM_CELLS):
            if failed_mask[j]:
                continue
            best_t = float(tilts[j])
            for t_val in TILT_LEVELS:
                cand_tilts = tilts.copy()
                cand_tilts[j] = float(t_val)
                kpi = compute_kpis(mix_gain_bank(gain_bank, cand_tilts), cand_tilts, powers)
                score = (kpi["qos_outage_pct"], -kpi["mean_sinr_db"])
                if score < best_score:
                    best_score = score
                    best_t = float(t_val)
                    best_kpi = kpi
            tilts[j] = best_t
    return best_kpi


def eval_random_search(
    gain_bank: Mapping[float, np.ndarray],
    failed_mask: np.ndarray,
    n_samples: int = 2000,
    seed: int = 42,
) -> dict:
    """Uniform random search over tilts and powers on healthy cells."""
    rng = np.random.default_rng(seed)
    tilt_arr = np.asarray(TILT_LEVELS, dtype=np.float32)
    best_kpi = None
    best_score = (float("inf"), float("inf"))

    for _ in range(n_samples):
        tilts = tilt_arr[rng.integers(0, len(tilt_arr), size=NUM_CELLS)]
        powers = rng.uniform(POWER_MIN_DBM, POWER_MAX_DBM, size=NUM_CELLS).astype(np.float32)
        powers[failed_mask] = FAILED_POWER_DBM
        kpi = compute_kpis(mix_gain_bank(gain_bank, tilts), tilts, powers)
        score = (kpi["qos_outage_pct"], -kpi["mean_sinr_db"])
        if score < best_score:
            best_score = score
            best_kpi = kpi
    assert best_kpi is not None
    return best_kpi


def build_outage_scenarios() -> list[tuple[str, str, np.ndarray]]:
    """Return list of (scenario_type, scenario_name, failed_mask) for 3 sites + 9 cells."""
    scenarios: list[tuple[str, str, np.ndarray]] = []
    for s_idx, s_name in enumerate(SITES):
        mask = np.zeros(NUM_CELLS, dtype=bool)
        mask[s_idx * SECTORS_PER_SITE : (s_idx + 1) * SECTORS_PER_SITE] = True
        scenarios.append(("site", s_name, mask))
    for c_idx, c_name in enumerate(CELL_NAMES):
        mask = np.zeros(NUM_CELLS, dtype=bool)
        mask[c_idx] = True
        scenarios.append(("cell", c_name, mask))
    return scenarios


def evaluate_baselines(
    seeds: Sequence[int] = GAIN_BANK_TEST_SEEDS,
    n_random: int = 2000,
    out_csv: Path = TABLES_DIR / "baselines.csv",
    force: bool = False,
) -> pd.DataFrame:
    """Evaluate no_action, max_power, greedy_tilt, random_search on held-out banks."""
    if out_csv.exists() and not force:
        print(f"Skipping baselines (exists): {out_csv}")
        return pd.read_csv(out_csv)

    scenarios = build_outage_scenarios()
    rows = []
    for seed in seeds:
        bank_path = DATA_DIR / f"gain_bank_seed{seed}.npz"
        gain_bank, _ = load_gain_bank(bank_path)
        for s_type, s_name, mask in scenarios:
            methods = {
                "no_action": eval_no_action(gain_bank, mask),
                "max_power": eval_max_power(gain_bank, mask),
                "greedy_tilt": eval_greedy_tilt(gain_bank, mask),
                "random_search": eval_random_search(gain_bank, mask, n_samples=n_random, seed=seed),
            }
            for m_name, kpi in methods.items():
                rows.append({
                    "layout_seed": int(seed),
                    "outage_type": s_type,
                    "scenario": s_name,
                    "method": m_name,
                    "qos_outage_pct": round(float(kpi["qos_outage_pct"]), 3),
                    "rlf_pct": round(float(kpi["rlf_pct"]), 3),
                    "mean_sinr_db": round(float(kpi["mean_sinr_db"]), 3),
                    "p05_sinr_db": round(float(kpi["p05_sinr_db"]), 3),
                    "p50_sinr_db": round(float(kpi["p50_sinr_db"]), 3),
                    "throughput_mbps": round(float(kpi["throughput_mbps"]), 3),
                })

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, encoding="utf-8")

    summary = (
        df.groupby(["outage_type", "method"], as_index=False)[
            ["qos_outage_pct", "mean_sinr_db", "p05_sinr_db", "p50_sinr_db", "throughput_mbps"]
        ]
        .mean()
        .round(2)
    )
    md_path = out_csv.with_suffix(".md")
    md_path.write_text(summary.to_markdown(index=False) + "\n", encoding="utf-8")
    print(f"Saved {out_csv} and {md_path}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 5G SON baselines on held-out gain banks.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(GAIN_BANK_TEST_SEEDS))
    parser.add_argument("--n-random", type=int, default=2000)
    parser.add_argument("--out", type=Path, default=TABLES_DIR / "baselines.csv")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    evaluate_baselines(seeds=args.seeds, n_random=args.n_random, out_csv=args.out, force=args.force)


if __name__ == "__main__":
    main()
