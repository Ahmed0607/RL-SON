"""Gymnasium environment for 5G SON outage compensation (v2)."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from son.config import (
    CELL_NAMES,
    DEFAULT_POWER_DBM,
    DEFAULT_TILT_DEG,
    FAILED_POWER_DBM,
    NUM_CELLS,
    POWER_MAX_DBM,
    POWER_MIN_DBM,
    POWER_PENALTY_REF_DBM,
    SECTORS_PER_SITE,
    TILT_LEVELS,
)
from son.kpi import compute_kpis, mix_gain_bank


class SonCompensationEnv(gym.Env):
    """5G SON outage compensation environment with 9-dim failed-cell mask and QoS reward.

    Supports single-sector and full-site outages, randomized UE-layout gain banks
    per episode, and normalized 36-dim observations for PPO.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        gain_banks: Sequence[Mapping[float, np.ndarray]] | Mapping[float, np.ndarray],
        tilt_levels: Sequence[float] = TILT_LEVELS,
        max_steps: int = 5,
        site_outage_prob: float = 0.5,
    ) -> None:
        super().__init__()
        if isinstance(gain_banks, Mapping):
            self.gain_banks = [dict(gain_banks)]
        else:
            self.gain_banks = [dict(gb) for gb in gain_banks]
        if not self.gain_banks:
            raise ValueError("gain_banks must contain at least one gain bank")

        self.tilt_levels = np.asarray(tilt_levels, dtype=np.float32)
        self.num_cells = NUM_CELLS
        self.max_steps = int(max_steps)
        self.site_outage_prob = float(site_outage_prob)

        # 18 continuous actions in [-1, 1]: 9 tilt indices + 9 transmit powers
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2 * self.num_cells,), dtype=np.float32
        )
        # 36 normalized observations:
        # [failed_mask(9), tilts_norm(9), powers_norm(9), cell_qos_ratios(9)]
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(4 * self.num_cells,), dtype=np.float32
        )

        self.active_bank_idx = 0
        self.step_count = 0
        self.failed_mask = np.zeros(self.num_cells, dtype=bool)
        self.tilts = np.full(self.num_cells, DEFAULT_TILT_DEG, dtype=np.float32)
        self.powers = np.full(self.num_cells, DEFAULT_POWER_DBM, dtype=np.float32)
        self.base_qos_pct = 0.0
        self.base_sinr_db = 0.0
        self.base_tp_mbps = 0.0

    def _evaluate(self, tilts: np.ndarray, powers: np.ndarray) -> dict[str, Any]:
        bank = self.gain_banks[self.active_bank_idx]
        g_mix = mix_gain_bank(bank, tilts)
        return compute_kpis(g_mix, tilts, powers)

    def _get_obs(self, cell_qos_ratios: np.ndarray) -> np.ndarray:
        mask_f = self.failed_mask.astype(np.float32)
        tilts_norm = np.clip(self.tilts / 20.0, 0.0, 1.0).astype(np.float32)
        powers_norm = np.where(
            self.failed_mask,
            -1.0,
            np.clip((self.powers - POWER_MIN_DBM) / (POWER_MAX_DBM - POWER_MIN_DBM), 0.0, 1.0),
        ).astype(np.float32)
        qos_f = np.clip(cell_qos_ratios, 0.0, 1.0).astype(np.float32)
        return np.concatenate([mask_f, tilts_norm, powers_norm, qos_f])

    def _sample_failed_mask(self, options: dict[str, Any] | None) -> np.ndarray:
        if options is not None:
            if "failed_mask" in options:
                mask = np.asarray(options["failed_mask"], dtype=bool)
                if mask.shape != (self.num_cells,):
                    raise ValueError(f"failed_mask must have shape ({self.num_cells},)")
                return mask
            if "site_id" in options:
                site_id = int(options["site_id"])
                mask = np.zeros(self.num_cells, dtype=bool)
                start = site_id * SECTORS_PER_SITE
                mask[start : start + SECTORS_PER_SITE] = True
                return mask
            if "cell_idx" in options:
                cell_idx = int(options["cell_idx"])
                mask = np.zeros(self.num_cells, dtype=bool)
                mask[cell_idx] = True
                return mask

        mask = np.zeros(self.num_cells, dtype=bool)
        if float(self.np_random.random()) < self.site_outage_prob:
            site_id = int(self.np_random.integers(0, self.num_cells // SECTORS_PER_SITE))
            start = site_id * SECTORS_PER_SITE
            mask[start : start + SECTORS_PER_SITE] = True
        else:
            cell_idx = int(self.np_random.integers(0, self.num_cells))
            mask[cell_idx] = True
        return mask

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self.step_count = 0

        if options is not None and "bank_idx" in options:
            self.active_bank_idx = int(options["bank_idx"])
        else:
            self.active_bank_idx = int(self.np_random.integers(0, len(self.gain_banks)))

        self.failed_mask = self._sample_failed_mask(options)
        self.tilts = np.full(self.num_cells, DEFAULT_TILT_DEG, dtype=np.float32)
        self.powers = np.full(self.num_cells, DEFAULT_POWER_DBM, dtype=np.float32)
        self.powers[self.failed_mask] = FAILED_POWER_DBM

        kpi = self._evaluate(self.tilts, self.powers)
        self.base_qos_pct = float(kpi["qos_outage_pct"])
        self.base_sinr_db = float(kpi["mean_sinr_db"])
        self.base_tp_mbps = float(kpi["throughput_mbps"])

        info = {
            "bank_idx": self.active_bank_idx,
            "failed_cells": [CELL_NAMES[i] for i in np.where(self.failed_mask)[0]],
            "base_qos_pct": self.base_qos_pct,
            "base_sinr_db": self.base_sinr_db,
            "base_tp_mbps": self.base_tp_mbps,
        }
        return self._get_obs(kpi["cell_qos_ratios"]), info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self.step_count += 1
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)

        t_idx = np.round((act[: self.num_cells] + 1.0) / 2.0 * (len(self.tilt_levels) - 1)).astype(int)
        self.tilts = self.tilt_levels[t_idx]
        self.powers = POWER_MIN_DBM + (act[self.num_cells :] + 1.0) / 2.0 * (POWER_MAX_DBM - POWER_MIN_DBM)
        self.powers[self.failed_mask] = FAILED_POWER_DBM

        kpi = self._evaluate(self.tilts, self.powers)
        qos_pct = float(kpi["qos_outage_pct"])
        mean_sinr = float(kpi["mean_sinr_db"])
        tp_mbps = float(kpi["throughput_mbps"])

        healthy = ~self.failed_mask
        power_pen = 0.05 * float(np.mean(np.maximum(self.powers[healthy] - POWER_PENALTY_REF_DBM, 0.0))) if np.any(healthy) else 0.0

        reward = float(
            1.5 * (self.base_qos_pct - qos_pct)
            + 0.3 * (mean_sinr - self.base_sinr_db)
            + 0.1 * (tp_mbps - self.base_tp_mbps)
            - power_pen
        )

        terminated = False
        truncated = self.step_count >= self.max_steps
        info = {
            "qos_outage_pct": qos_pct,
            "rlf_pct": float(kpi["rlf_pct"]),
            "mean_sinr_db": mean_sinr,
            "p05_sinr_db": float(kpi["p05_sinr_db"]),
            "p50_sinr_db": float(kpi["p50_sinr_db"]),
            "throughput_mbps": tp_mbps,
        }
        return self._get_obs(kpi["cell_qos_ratios"]), reward, terminated, truncated, info
