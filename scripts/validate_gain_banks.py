"""Validate gain-bank files and write results/tables/gain_bank_inventory.csv (Phase L)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from son.config import (  # noqa: E402
    GAIN_BANK_TEST_SEEDS,
    NUM_CELLS,
    TILT_LEVELS,
    TRAIN_SEEDS_V3,
    VAL_SEEDS,
)


def _split_for(seed: int) -> str:
    if seed in TRAIN_SEEDS_V3:
        return "train"
    if seed in VAL_SEEDS:
        return "val"
    if seed in GAIN_BANK_TEST_SEEDS:
        return "test"
    return "unknown"


def inspect_gain_bank(path: Path) -> dict:
    """Load one .npz gain bank, verify shapes/finiteness, and return inventory stats."""
    with np.load(path) as data:
        files = set(data.files)
        expected = {f"tilt_{int(t)}" for t in TILT_LEVELS} | {"outdoor_idx", "ue_xy_outdoor"}
        missing = sorted(expected - files)
        if missing:
            raise ValueError(f"{path.name}: missing keys {missing}")

        outdoor_idx = np.asarray(data["outdoor_idx"])
        ue_xy = np.asarray(data["ue_xy_outdoor"])
        n_ues = len(outdoor_idx)

        if ue_xy.shape != (n_ues, 2):
            raise ValueError(f"{path.name}: ue_xy_outdoor shape {ue_xy.shape} != {(n_ues, 2)}")

        gains = {}
        for tilt in TILT_LEVELS:
            arr = np.asarray(data[f"tilt_{int(tilt)}"], dtype=np.float64)
            if arr.shape != (n_ues, NUM_CELLS):
                raise ValueError(f"{path.name}: tilt_{int(tilt)} shape {arr.shape} != {(n_ues, NUM_CELLS)}")
            if not np.all(np.isfinite(arr)) or np.any(arr <= 0):
                raise ValueError(f"{path.name}: non-finite or non-positive gains in tilt_{int(tilt)}")
            gains[tilt] = arr

    # Reference: 43 dBm at 10 deg, 52 PRBs (matches the builder's outdoor filter).
    g_ref = gains[10.0]
    rsrp_ref = 43.0 + 10.0 * np.log10(g_ref) - 10.0 * np.log10(12.0 * 52)
    best_rsrp = np.max(rsrp_ref, axis=1)

    return {
        "seed": int(path.stem.split("seed")[-1]),
        "split": _split_for(int(path.stem.split("seed")[-1])),
        "n_ues": int(n_ues),
        "mean_best_rsrp_dbm": round(float(np.mean(best_rsrp)), 3),
        "min_gain": float(np.min([g.min() for g in gains.values()])),
        "max_gain": float(np.max([g.max() for g in gains.values()])),
        "file": path.name,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate gain banks and write inventory CSV.")
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(range(301, 317)) + list(VAL_SEEDS),
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/tables/gain_bank_inventory.csv"),
    )
    args = parser.parse_args()

    rows = []
    for seed in args.seeds:
        path = args.data_dir / f"gain_bank_seed{seed}.npz"
        if not path.exists():
            raise FileNotFoundError(f"Missing gain bank: {path}")
        rows.append(inspect_gain_bank(path))

    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, encoding="utf-8")
    print(df.to_string(index=False))
    print(f"\nSaved {args.out} ({len(df)} layouts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
