"""Load and validate precomputed 3D ray-tracing gain banks (no Sionna import at module level)."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

from son.config import NUM_CELLS, TILT_LEVELS


def load_gain_bank(
    path: str | Path,
    tilt_levels: Iterable[float] = TILT_LEVELS,
) -> tuple[dict[float, np.ndarray], np.ndarray | None]:
    """Load a compressed .npz gain bank into a tilt-indexed dictionary.

    Args:
        path: Path to the .npz file (e.g. data/gain_bank_clean.npz).
        tilt_levels: Expected tilt angles in degrees.

    Returns:
        Tuple of (gain_bank_dict, outdoor_idx_or_none).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Gain bank not found: {path}")

    with np.load(path) as data:
        gain_bank: dict[float, np.ndarray] = {}
        expected_shape: tuple[int, int] | None = None
        for t in tilt_levels:
            key = f"tilt_{int(round(t))}"
            if key not in data.files:
                raise KeyError(f"Missing key '{key}' in {path}. Found: {data.files}")
            arr = np.asarray(data[key], dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1] != NUM_CELLS:
                raise ValueError(f"Invalid shape {arr.shape} for {key} in {path}; expected (N, {NUM_CELLS})")
            if expected_shape is None:
                expected_shape = arr.shape
            elif arr.shape != expected_shape:
                raise ValueError(f"Shape mismatch for {key}: {arr.shape} vs {expected_shape}")
            if not np.all(np.isfinite(arr)) or np.any(arr <= 0):
                raise ValueError(f"Non-finite or non-positive gains in {key} of {path}")
            gain_bank[float(t)] = arr

        outdoor_idx = np.asarray(data["outdoor_idx"]) if "outdoor_idx" in data.files else None
    return gain_bank, outdoor_idx
