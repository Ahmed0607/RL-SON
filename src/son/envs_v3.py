"""Gymnasium environment v3 for 5G SON outage compensation (Phase N).

Differences from ``son.envs.SonCompensationEnv`` (v2, frozen):
- **Discrete action space** ``MultiDiscrete([5]*9 + [6]*9)``: one of 5 tilt
  levels and one of 6 power levels per cell. Actions of failed cells are
  ignored (their power stays at the failed level).
- **Rich observation** (83 dims): failed mask, current tilt/power, per-cell
  QoS / load / mean SINR / mean RSRP, step fraction, base QoS and the previous
  action. Every quantity is measurable by a real network controller.
- **Selectable reward** (``reward="a"|"b"|"c"``), compared on validation
  layouts only.
- **Best-of-episode tracking** so the controller can keep the best measured
  configuration among its 5 evaluations (``info["best_qos_outage_pct"]``).
- Optional controls used by the Phase P stress tests: custom start tilt/power,
  UE-density subsampling and double-cell outages.

The environment never changes the map, tower positions or KPI formulas; it only
changes the action/observation/reward interface around ``son.kpi``.
"""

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

# Six discrete power levels (Phase N1). 34--48 dBm is the frozen legal range.
POWER_LEVELS_V3 = (34.0, 37.0, 40.0, 43.0, 46.0, 48.0)

# Number of observation features: 7 per-cell blocks of 9 + 2 scalars + 18 action dims.
OBS_DIM_V3 = 7 * NUM_CELLS + 2 + 2 * NUM_CELLS

# Phase Q ablation: the old v2 observation has four 9-dim blocks.
OBS_DIM_V2_COMPAT = 4 * NUM_CELLS

REWARD_OPTIONS = ("a", "b", "c")
ACTION_MODES = ("discrete", "continuous")
OBS_MODES = ("rich", "v2")


def _build_action_space(num_cells: int = NUM_CELLS) -> spaces.MultiDiscrete:
    return spaces.MultiDiscrete([len(TILT_LEVELS)] * num_cells + [len(POWER_LEVELS_V3)] * num_cells)


def _build_continuous_action_space(num_cells: int = NUM_CELLS) -> spaces.Box:
    """Same 18-dim continuous action space as the frozen v2 env."""
    return spaces.Box(
        low=-1.0, high=1.0, shape=(2 * num_cells,), dtype=np.float32
    )


class SonCompensationEnvV3(gym.Env):
    """Discrete-action 5G SON outage-compensation environment (Phase N).

    Args:
        gain_banks: One gain bank (dict tilt -> (n_ues, 9)) or a list of banks.
        max_steps: Episode length in network evaluations (default 5).
        reward: Reward variant.
            ``"a"``: v2 reward (QoS + SINR + throughput - power penalty).
            ``"b"``: incremental QoS improvement plus a final improvement bonus.
            ``"c"``: ``"a"`` plus a 5th-percentile-SINR term.
        site_outage_prob: Probability that a sampled outage is a full site.
        double_outage_prob: Probability that a sampled outage is two distinct cells.
        start_tilt_deg: Initial tilt for every cell (Phase P stress option).
        start_power_dbm: Initial power for every cell (Phase P stress option).
        action_mode: ``"discrete"`` (the chosen Phase N setup) or
            ``"continuous"`` (18-dim Box, the Phase Q action-space ablation).
        obs_mode: ``"rich"`` (83-dim Phase N observation) or ``"v2"`` (the
            original 36-dim observation, Phase Q observation ablation).
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        gain_banks: Sequence[Mapping[float, np.ndarray]] | Mapping[float, np.ndarray],
        max_steps: int = 5,
        reward: str = "a",
        site_outage_prob: float = 0.5,
        double_outage_prob: float = 0.0,
        start_tilt_deg: float = DEFAULT_TILT_DEG,
        start_power_dbm: float = DEFAULT_POWER_DBM,
        action_mode: str = "discrete",
        obs_mode: str = "rich",
    ) -> None:
        super().__init__()
        if reward not in REWARD_OPTIONS:
            raise ValueError(f"reward must be one of {REWARD_OPTIONS}, got {reward!r}")
        if action_mode not in ACTION_MODES:
            raise ValueError(f"action_mode must be one of {ACTION_MODES}, got {action_mode!r}")
        if obs_mode not in OBS_MODES:
            raise ValueError(f"obs_mode must be one of {OBS_MODES}, got {obs_mode!r}")
        if isinstance(gain_banks, Mapping):
            self.gain_banks = [dict(gain_banks)]
        else:
            self.gain_banks = [dict(gb) for gb in gain_banks]
        if not self.gain_banks:
            raise ValueError("gain_banks must contain at least one gain bank")

        self.num_cells = NUM_CELLS
        self.max_steps = int(max_steps)
        self.reward = reward
        self.site_outage_prob = float(site_outage_prob)
        self.double_outage_prob = float(double_outage_prob)
        self.start_tilt_deg = float(start_tilt_deg)
        self.start_power_dbm = float(start_power_dbm)
        self.action_mode = action_mode
        self.obs_mode = obs_mode

        self.tilt_levels = np.asarray(TILT_LEVELS, dtype=np.float32)
        self.power_levels = np.asarray(POWER_LEVELS_V3, dtype=np.float32)

        if self.action_mode == "continuous":
            self.action_space = _build_continuous_action_space(self.num_cells)
        else:
            self.action_space = _build_action_space(self.num_cells)
        obs_dim = OBS_DIM_V3 if self.obs_mode == "rich" else OBS_DIM_V2_COMPAT
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )

        self.active_bank_idx = 0
        self.step_count = 0
        self.failed_mask = np.zeros(self.num_cells, dtype=bool)
        self.physical_mask = np.zeros(self.num_cells, dtype=bool)
        self.tilts = np.full(self.num_cells, self.start_tilt_deg, dtype=np.float32)
        self.powers = np.full(self.num_cells, self.start_power_dbm, dtype=np.float32)
        self.prev_tilt_idx = np.zeros(self.num_cells, dtype=np.int64)
        self.prev_power_idx = np.zeros(self.num_cells, dtype=np.int64)
        self.ue_indices: np.ndarray | None = None

        self.base_qos_pct = 0.0
        self.base_sinr_db = 0.0
        self.base_p05_sinr_db = 0.0
        self.base_tp_mbps = 0.0
        self.prev_qos_pct = 0.0

        self.best_kpi: dict[str, Any] | None = None
        self.best_tilts = self.tilts.copy()
        self.best_powers = self.powers.copy()
        self.best_score = (float("inf"), float("inf"))

    # ------------------------------------------------------------------ helpers
    def _evaluate(self, tilts: np.ndarray, powers: np.ndarray) -> dict[str, Any]:
        bank = self.gain_banks[self.active_bank_idx]
        g_mix = mix_gain_bank(bank, tilts)
        if self.ue_indices is not None:
            g_mix = g_mix[self.ue_indices]
        return compute_kpis(g_mix, tilts, powers)

    def _default_indices(self) -> tuple[np.ndarray, np.ndarray]:
        tilt_idx = np.array(
            [int(np.argmin(np.abs(self.tilt_levels - self.start_tilt_deg)))] * self.num_cells,
            dtype=np.int64,
        )
        power_idx = np.array(
            [int(np.argmin(np.abs(self.power_levels - self.start_power_dbm)))] * self.num_cells,
            dtype=np.int64,
        )
        return tilt_idx, power_idx

    def _get_obs(self, kpi: dict[str, Any]) -> np.ndarray:
        n_ues = max(int(kpi["sinr_db"].size), 1)
        mask_f = self.failed_mask.astype(np.float32)

        if self.obs_mode == "v2":
            # Original 36-dim observation from ``son.envs.SonCompensationEnv``.
            tilts_v2 = np.clip(self.tilts / 20.0, 0.0, 1.0).astype(np.float32)
            powers_v2 = np.where(
                self.failed_mask,
                -1.0,
                np.clip(
                    (self.powers - POWER_MIN_DBM) / (POWER_MAX_DBM - POWER_MIN_DBM), 0.0, 1.0
                ),
            ).astype(np.float32)
            qos_v2 = np.clip(kpi["cell_qos_ratios"], 0.0, 1.0).astype(np.float32)
            return np.clip(
                np.concatenate([mask_f, tilts_v2, powers_v2, qos_v2]), -1.0, 1.0
            ).astype(np.float32)

        tilt_norm = np.clip(self.tilts / float(self.tilt_levels[-1]), 0.0, 1.0)
        power_norm = np.where(
            self.failed_mask,
            -1.0,
            np.clip(
                (self.powers - POWER_MIN_DBM) / (POWER_MAX_DBM - POWER_MIN_DBM), 0.0, 1.0
            ),
        )
        qos_ratio = np.clip(kpi["cell_qos_ratios"], 0.0, 1.0)
        load_fraction = np.clip(kpi["cell_loads"] / n_ues, 0.0, 1.0)
        sinr_norm = np.clip((kpi["cell_mean_sinr_db"] + 10.0) / 30.0, 0.0, 1.0)
        rsrp_norm = np.clip((kpi["cell_mean_rsrp_dbm"] + 140.0) / 60.0, 0.0, 1.0)

        step_fraction = np.array([self.step_count / max(self.max_steps, 1)], dtype=np.float32)
        base_qos = np.array([self.base_qos_pct / 100.0], dtype=np.float32)

        prev_tilt = self.prev_tilt_idx.astype(np.float32) / max(len(self.tilt_levels) - 1, 1)
        prev_power = np.where(
            self.failed_mask,
            -1.0,
            self.prev_power_idx.astype(np.float32) / max(len(self.power_levels) - 1, 1),
        )

        obs = np.concatenate(
            [
                mask_f,
                tilt_norm.astype(np.float32),
                power_norm.astype(np.float32),
                qos_ratio.astype(np.float32),
                load_fraction.astype(np.float32),
                sinr_norm.astype(np.float32),
                rsrp_norm.astype(np.float32),
                step_fraction,
                base_qos,
                prev_tilt.astype(np.float32),
                prev_power.astype(np.float32),
            ]
        )
        return np.clip(obs, -1.0, 1.0).astype(np.float32)

    def _sample_failed_mask(self, options: dict[str, Any] | None) -> np.ndarray:
        if options is not None:
            if "failed_mask" in options:
                mask = np.asarray(options["failed_mask"], dtype=bool)
                if mask.shape != (self.num_cells,):
                    raise ValueError(f"failed_mask must have shape ({self.num_cells},)")
                return mask
            if "site_id" in options:
                mask = np.zeros(self.num_cells, dtype=bool)
                start = int(options["site_id"]) * SECTORS_PER_SITE
                mask[start : start + SECTORS_PER_SITE] = True
                return mask
            if "cell_idx" in options:
                mask = np.zeros(self.num_cells, dtype=bool)
                mask[int(options["cell_idx"])] = True
                return mask

        mask = np.zeros(self.num_cells, dtype=bool)
        u = float(self.np_random.random())
        if u < self.double_outage_prob:
            pair = self.np_random.choice(self.num_cells, size=2, replace=False)
            mask[pair] = True
        elif u < self.double_outage_prob + self.site_outage_prob:
            site_id = int(self.np_random.integers(0, self.num_cells // SECTORS_PER_SITE))
            start = site_id * SECTORS_PER_SITE
            mask[start : start + SECTORS_PER_SITE] = True
        else:
            mask[int(self.np_random.integers(0, self.num_cells))] = True
        return mask

    def _score(self, kpi: dict[str, Any]) -> tuple[float, float]:
        return (float(kpi["qos_outage_pct"]), -float(kpi["mean_sinr_db"]))

    def _track_best(self, kpi: dict[str, Any]) -> None:
        score = self._score(kpi)
        if score < self.best_score:
            self.best_score = score
            self.best_kpi = {key: kpi[key] for key in kpi}
            self.best_tilts = self.tilts.copy()
            self.best_powers = self.powers.copy()

    def _reward(self, kpi: dict[str, Any], truncated: bool) -> float:
        qos_pct = float(kpi["qos_outage_pct"])
        mean_sinr = float(kpi["mean_sinr_db"])
        tp_mbps = float(kpi["throughput_mbps"])
        p05_sinr = float(kpi["p05_sinr_db"])

        if self.reward == "b":
            # Incremental QoS gain plus a final bonus for total improvement.
            reward = (self.prev_qos_pct - qos_pct) / 10.0
            if truncated:
                reward += 1.5 * (self.base_qos_pct - qos_pct) / 10.0
            return float(reward)

        healthy = ~self.failed_mask
        power_pen = (
            0.05 * float(np.mean(np.maximum(self.powers[healthy] - POWER_PENALTY_REF_DBM, 0.0)))
            if np.any(healthy)
            else 0.0
        )
        reward = (
            1.5 * (self.base_qos_pct - qos_pct)
            + 0.3 * (mean_sinr - self.base_sinr_db)
            + 0.1 * (tp_mbps - self.base_tp_mbps)
            - power_pen
        )
        if self.reward == "c":
            reward += 0.2 * (p05_sinr - self.base_p05_sinr_db)
        return float(reward)

    # ----------------------------------------------------------------- gym API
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
        if options is not None and options.get("physical_failed_mask") is not None:
            physical = np.asarray(options["physical_failed_mask"], dtype=bool)
            if physical.shape != (self.num_cells,):
                raise ValueError(f"physical_failed_mask must have shape ({self.num_cells},)")
            self.physical_mask = physical
        else:
            self.physical_mask = self.failed_mask.copy()

        if options is not None and "start_tilt_deg" in options:
            self.start_tilt_deg = float(options["start_tilt_deg"])
        if options is not None and "start_power_dbm" in options:
            self.start_power_dbm = float(options["start_power_dbm"])

        self.ue_indices = None
        if options is not None and options.get("ue_indices") is not None:
            self.ue_indices = np.asarray(options["ue_indices"], dtype=np.int64)
        elif options is not None and options.get("ue_fraction") is not None:
            bank = self.gain_banks[self.active_bank_idx]
            n_ues = next(iter(bank.values())).shape[0]
            frac = float(np.clip(options["ue_fraction"], 0.05, 1.0))
            n_keep = max(int(round(frac * n_ues)), 1)
            self.ue_indices = np.sort(self.np_random.choice(n_ues, size=n_keep, replace=False))

        self.tilts = np.full(self.num_cells, self.start_tilt_deg, dtype=np.float32)
        self.powers = np.full(self.num_cells, self.start_power_dbm, dtype=np.float32)
        self.powers[self.physical_mask] = FAILED_POWER_DBM
        self.prev_tilt_idx, self.prev_power_idx = self._default_indices()
        self.prev_tilt_idx[self.failed_mask] = -1

        kpi = self._evaluate(self.tilts, self.powers)
        self.base_qos_pct = float(kpi["qos_outage_pct"])
        self.base_sinr_db = float(kpi["mean_sinr_db"])
        self.base_p05_sinr_db = float(kpi["p05_sinr_db"])
        self.base_tp_mbps = float(kpi["throughput_mbps"])
        self.prev_qos_pct = self.base_qos_pct

        self.best_kpi = {key: kpi[key] for key in kpi}
        self.best_tilts = self.tilts.copy()
        self.best_powers = self.powers.copy()
        self.best_score = self._score(kpi)

        info = {
            "bank_idx": self.active_bank_idx,
            "failed_cells": [CELL_NAMES[i] for i in np.where(self.failed_mask)[0]],
            "base_qos_pct": self.base_qos_pct,
            "base_sinr_db": self.base_sinr_db,
            "base_p05_sinr_db": self.base_p05_sinr_db,
            "base_tp_mbps": self.base_tp_mbps,
            "n_ues": int(kpi["sinr_db"].size),
            "best_qos_outage_pct": float(self.best_kpi["qos_outage_pct"]),
        }
        return self._get_obs(kpi), info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self.step_count += 1
        if self.action_mode == "continuous":
            act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0).reshape(-1)
            if act.shape != (2 * self.num_cells,):
                raise ValueError(
                    f"action must have shape ({2 * self.num_cells},), got {act.shape}"
                )
            tilt_idx = np.round(
                (act[: self.num_cells] + 1.0) / 2.0 * (len(self.tilt_levels) - 1)
            ).astype(np.int64)
            new_tilts = self.tilt_levels[tilt_idx]
            new_powers = POWER_MIN_DBM + (act[self.num_cells :] + 1.0) / 2.0 * (
                POWER_MAX_DBM - POWER_MIN_DBM
            )
            power_idx = np.argmin(
                np.abs(new_powers[:, None] - self.power_levels[None, :]), axis=1
            ).astype(np.int64)
        else:
            act = np.asarray(action).astype(np.int64).reshape(-1)
            if act.shape != (2 * self.num_cells,):
                raise ValueError(
                    f"action must have shape ({2 * self.num_cells},), got {act.shape}"
                )
            tilt_idx = np.clip(act[: self.num_cells], 0, len(self.tilt_levels) - 1)
            power_idx = np.clip(act[self.num_cells :], 0, len(self.power_levels) - 1)
            new_tilts = self.tilt_levels[tilt_idx]
            new_powers = self.power_levels[power_idx]

        healthy = ~self.failed_mask
        self.tilts = np.where(healthy, new_tilts, self.tilts).astype(np.float32)
        self.powers = np.where(healthy, new_powers, self.powers).astype(np.float32)
        # Cells that are physically down stay down even if the controller missed them.
        self.powers[self.physical_mask] = FAILED_POWER_DBM

        self.prev_tilt_idx = np.where(healthy, tilt_idx, -1).astype(np.int64)
        self.prev_power_idx = np.where(healthy, power_idx, -1).astype(np.int64)

        kpi = self._evaluate(self.tilts, self.powers)
        self._track_best(kpi)

        truncated = self.step_count >= self.max_steps
        reward = self._reward(kpi, truncated)
        self.prev_qos_pct = float(kpi["qos_outage_pct"])

        info = {
            "qos_outage_pct": float(kpi["qos_outage_pct"]),
            "rlf_pct": float(kpi["rlf_pct"]),
            "mean_sinr_db": float(kpi["mean_sinr_db"]),
            "p05_sinr_db": float(kpi["p05_sinr_db"]),
            "p50_sinr_db": float(kpi["p50_sinr_db"]),
            "throughput_mbps": float(kpi["throughput_mbps"]),
            "mean_rsrp_dbm": float(kpi["mean_rsrp_dbm"]),
            "n_ues": int(kpi["sinr_db"].size),
            "best_qos_outage_pct": float(self.best_kpi["qos_outage_pct"]),
            "best_config": {
                "tilts": self.best_tilts.tolist(),
                "powers": self.best_powers.tolist(),
            },
        }
        return self._get_obs(kpi), reward, False, truncated, info

    def render(self) -> None:  # pragma: no cover - no visualisation needed
        raise NotImplementedError("SonCompensationEnvV3 has no render mode")

    def best_snapshot(self) -> dict[str, Any]:
        """Return the best measured configuration of the current episode."""
        assert self.best_kpi is not None
        return {
            "kpi": self.best_kpi,
            "tilts": self.best_tilts.copy(),
            "powers": self.best_powers.copy(),
        }


__all__ = [
    "SonCompensationEnvV3",
    "POWER_LEVELS_V3",
    "OBS_DIM_V3",
    "OBS_DIM_V2_COMPAT",
    "REWARD_OPTIONS",
    "ACTION_MODES",
    "OBS_MODES",
]
