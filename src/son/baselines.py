"""Baseline compensation policies evaluated on held-out gain banks."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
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

# Six power levels used by the budgeted coordinate-descent / annealing baselines.
POWER_LEVELS = (34.0, 37.0, 40.0, 43.0, 46.0, 48.0)
SNAPSHOT_METRICS = ("qos_outage_pct", "mean_sinr_db", "p05_sinr_db", "p50_sinr_db", "throughput_mbps")


@dataclass
class BudgetResult:
    """Best configuration found and the exact number of network evaluations used."""

    best_kpi: dict
    n_evaluations: int
    curve: dict[int, dict[str, float]]


def _eval_config(gain_bank: Mapping[float, np.ndarray], tilts: np.ndarray, powers: np.ndarray) -> dict:
    return compute_kpis(mix_gain_bank(gain_bank, tilts), tilts, powers)


def _score(kpi: dict) -> tuple[float, float]:
    return (float(kpi["qos_outage_pct"]), -float(kpi["mean_sinr_db"]))


def _snapshot(kpi: dict) -> dict[str, float]:
    return {name: float(kpi[name]) for name in SNAPSHOT_METRICS}


def random_search(
    gain_bank: Mapping[float, np.ndarray],
    failed_mask: np.ndarray,
    budget: int = 2000,
    seed: int = 42,
    checkpoints: Sequence[int] | None = None,
) -> BudgetResult:
    """Uniform random search with an explicit evaluation budget (Phase M)."""
    if budget < 1:
        raise ValueError("budget must be >= 1")
    rng = np.random.default_rng(seed)
    tilt_arr = np.asarray(TILT_LEVELS, dtype=np.float32)
    checkpoints = set(int(c) for c in (checkpoints or []))
    best_kpi = None
    best_score = (float("inf"), float("inf"))
    curve: dict[int, dict[str, float]] = {}

    for n in range(1, int(budget) + 1):
        tilts = tilt_arr[rng.integers(0, len(tilt_arr), size=NUM_CELLS)]
        powers = rng.uniform(POWER_MIN_DBM, POWER_MAX_DBM, size=NUM_CELLS).astype(np.float32)
        powers[failed_mask] = FAILED_POWER_DBM
        kpi = _eval_config(gain_bank, tilts, powers)
        score = _score(kpi)
        if score < best_score:
            best_score = score
            best_kpi = kpi
        if n in checkpoints:
            curve[n] = _snapshot(best_kpi)

    assert best_kpi is not None
    return BudgetResult(best_kpi=best_kpi, n_evaluations=int(budget), curve=curve)


def best_of_many(
    gain_bank: Mapping[float, np.ndarray],
    failed_mask: np.ndarray,
    budget: int = 20_000,
    seed: int = 42,
    checkpoints: Sequence[int] | None = None,
) -> BudgetResult:
    """High-budget random-search reference (Phase M).

    Kept as a "best of many" reference, not a true upper bound: the validation
    curve shows simulated annealing at 2k evaluations beats it.
    """
    return random_search(gain_bank, failed_mask, budget=budget, seed=seed, checkpoints=checkpoints)


def coordinate_descent(
    gain_bank: Mapping[float, np.ndarray],
    failed_mask: np.ndarray,
    budget: int = 200,
    checkpoints: Sequence[int] | None = None,
) -> BudgetResult:
    """Coordinate descent over tilts first, then the 6 discrete power levels (Phase M)."""
    if budget < 1:
        raise ValueError("budget must be >= 1")
    checkpoints = set(int(c) for c in (checkpoints or []))

    cur_tilts = np.full(NUM_CELLS, DEFAULT_TILT_DEG, dtype=np.float32)
    cur_powers = np.full(NUM_CELLS, DEFAULT_POWER_DBM, dtype=np.float32)
    cur_powers[failed_mask] = FAILED_POWER_DBM
    cur_kpi = _eval_config(gain_bank, cur_tilts, cur_powers)
    n = 1
    best_kpi = cur_kpi
    best_score = _score(cur_kpi)
    curve: dict[int, dict[str, float]] = {1: _snapshot(best_kpi)} if 1 in checkpoints else {}

    improved = True
    while n < budget and improved:
        improved = False
        # Tilt pass
        for j in range(NUM_CELLS):
            if failed_mask[j]:
                continue
            for t_val in TILT_LEVELS:
                if n >= budget:
                    break
                cand_tilts = cur_tilts.copy()
                cand_tilts[j] = float(t_val)
                kpi = _eval_config(gain_bank, cand_tilts, cur_powers)
                n += 1
                score = _score(kpi)
                if score < _score(cur_kpi):
                    cur_tilts, cur_kpi = cand_tilts, kpi
                    improved = True
                if score < best_score:
                    best_score, best_kpi = score, kpi
                if n in checkpoints:
                    curve[n] = _snapshot(best_kpi)
        # Power pass
        for j in range(NUM_CELLS):
            if failed_mask[j]:
                continue
            for p_val in POWER_LEVELS:
                if n >= budget:
                    break
                cand_powers = cur_powers.copy()
                cand_powers[j] = float(p_val)
                kpi = _eval_config(gain_bank, cur_tilts, cand_powers)
                n += 1
                score = _score(kpi)
                if score < _score(cur_kpi):
                    cur_powers, cur_kpi = cand_powers, kpi
                    improved = True
                if score < best_score:
                    best_score, best_kpi = score, kpi
                if n in checkpoints:
                    curve[n] = _snapshot(best_kpi)

    return BudgetResult(best_kpi=best_kpi, n_evaluations=n, curve=curve)


def simulated_annealing(
    gain_bank: Mapping[float, np.ndarray],
    failed_mask: np.ndarray,
    budget: int = 200,
    seed: int = 42,
    checkpoints: Sequence[int] | None = None,
) -> BudgetResult:
    """Simulated annealing over one-cell tilt/power moves (Phase M)."""
    if budget < 1:
        raise ValueError("budget must be >= 1")
    checkpoints = set(int(c) for c in (checkpoints or []))
    rng = np.random.default_rng(seed)
    healthy = np.where(~failed_mask)[0]
    if len(healthy) == 0:
        raise ValueError("simulated_annealing requires at least one healthy cell")

    cur_tilts = np.full(NUM_CELLS, DEFAULT_TILT_DEG, dtype=np.float32)
    cur_powers = np.full(NUM_CELLS, DEFAULT_POWER_DBM, dtype=np.float32)
    cur_powers[failed_mask] = FAILED_POWER_DBM
    cur_kpi = _eval_config(gain_bank, cur_tilts, cur_powers)
    n = 1
    best_kpi = cur_kpi
    best_score = _score(cur_kpi)
    curve: dict[int, dict[str, float]] = {1: _snapshot(best_kpi)} if 1 in checkpoints else {}

    t0, t_end = 1.0, 0.01
    for step in range(2, int(budget) + 1):
        temp = t0 * (t_end / t0) ** ((step - 1) / max(int(budget) - 1, 1))
        j = int(healthy[rng.integers(0, len(healthy))])
        cand_tilts = cur_tilts.copy()
        cand_powers = cur_powers.copy()
        if rng.random() < 0.5:
            cand_tilts[j] = float(TILT_LEVELS[rng.integers(0, len(TILT_LEVELS))])
        else:
            cand_powers[j] = float(POWER_LEVELS[rng.integers(0, len(POWER_LEVELS))])
        cand_powers[failed_mask] = FAILED_POWER_DBM
        kpi = _eval_config(gain_bank, cand_tilts, cand_powers)
        n = step
        delta = float(kpi["qos_outage_pct"]) - float(cur_kpi["qos_outage_pct"])
        if delta <= 0.0 or rng.random() < float(np.exp(-delta / max(temp, 1e-9))):
            cur_tilts, cur_powers, cur_kpi = cand_tilts, cand_powers, kpi
        score = _score(kpi)
        if score < best_score:
            best_score, best_kpi = score, kpi
        if n in checkpoints:
            curve[n] = _snapshot(best_kpi)

    return BudgetResult(best_kpi=best_kpi, n_evaluations=n, curve=curve)


def simulated_annealing_from(
    gain_bank: Mapping[float, np.ndarray],
    failed_mask: np.ndarray,
    init_tilts: np.ndarray,
    init_powers: np.ndarray,
    budget: int = 200,
    seed: int = 42,
    checkpoints: Sequence[int] | None = None,
) -> BudgetResult:
    """Simulated annealing that starts from a given configuration (Phase N7).

    ``budget`` counts network evaluations *including* the measurement of the
    starting configuration (evaluation #1). The caller adds the initial outage
    measurement and the PPO episode (5 evaluations) separately.
    """
    if budget < 1:
        raise ValueError("budget must be >= 1")
    checkpoints = set(int(c) for c in (checkpoints or []))
    rng = np.random.default_rng(seed)
    healthy = np.where(~failed_mask)[0]
    if len(healthy) == 0:
        raise ValueError("simulated_annealing_from requires at least one healthy cell")

    cur_tilts = np.asarray(init_tilts, dtype=np.float32).copy()
    cur_powers = np.asarray(init_powers, dtype=np.float32).copy()
    cur_powers[failed_mask] = FAILED_POWER_DBM
    cur_kpi = _eval_config(gain_bank, cur_tilts, cur_powers)
    n = 1
    best_kpi = cur_kpi
    best_score = _score(cur_kpi)
    curve: dict[int, dict[str, float]] = {1: _snapshot(best_kpi)} if 1 in checkpoints else {}

    t0, t_end = 1.0, 0.01
    for step in range(2, int(budget) + 1):
        temp = t0 * (t_end / t0) ** ((step - 1) / max(int(budget) - 1, 1))
        j = int(healthy[rng.integers(0, len(healthy))])
        cand_tilts = cur_tilts.copy()
        cand_powers = cur_powers.copy()
        if rng.random() < 0.5:
            cand_tilts[j] = float(TILT_LEVELS[rng.integers(0, len(TILT_LEVELS))])
        else:
            cand_powers[j] = float(POWER_LEVELS[rng.integers(0, len(POWER_LEVELS))])
        cand_powers[failed_mask] = FAILED_POWER_DBM
        kpi = _eval_config(gain_bank, cand_tilts, cand_powers)
        n = step
        delta = float(kpi["qos_outage_pct"]) - float(cur_kpi["qos_outage_pct"])
        if delta <= 0.0 or rng.random() < float(np.exp(-delta / max(temp, 1e-9))):
            cur_tilts, cur_powers, cur_kpi = cand_tilts, cand_powers, kpi
        score = _score(kpi)
        if score < best_score:
            best_score, best_kpi = score, kpi
        if n in checkpoints:
            curve[n] = _snapshot(best_kpi)

    return BudgetResult(best_kpi=best_kpi, n_evaluations=n, curve=curve)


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
