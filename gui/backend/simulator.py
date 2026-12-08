"""Read-only simulation and model-inference engine for the 5G SON NOC GUI.

Never writes to data/, models/, or results/. All KPI math comes directly from
``son.kpi`` and all models are loaded lazily from ``models/``.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Literal

import numpy as np
from stable_baselines3 import PPO, SAC

from son.baselines import POWER_LEVELS, _score
from son.config import (
    BANDWIDTH_HZ,
    CELL_NAMES,
    DATA_DIR,
    DEFAULT_POWER_DBM,
    DEFAULT_TILT_DEG,
    FAILED_POWER_DBM,
    GAIN_BANK_TEST_SEEDS,
    GAIN_BANK_TRAIN_SEEDS,
    MODELS_DIR,
    NUM_CELLS,
    POWER_MAX_DBM,
    POWER_MIN_DBM,
    QOS_RSRP_DBM,
    QOS_SINR_DB,
    RLF_RSRP_DBM,
    RLF_SINR_DB,
    SECTOR_YAWS_DEG,
    SECTORS_PER_SITE,
    SEEDS,
    SITE_POSITIONS_CLEAN,
    SITES,
    TILT_LEVELS,
    TRAIN_SEEDS_V3,
    V1_PPO_PATH,
    VAL_SEEDS,
)
from son.envs import SonCompensationEnv
from son.envs_v3 import POWER_LEVELS_V3, SonCompensationEnvV3
from son.gain_bank import load_gain_bank
from son.kpi import compute_kpis, mix_gain_bank

CellFaultState = Literal["healthy", "failed", "partial"]
ModelName = Literal[
    "no_action",
    "max_power",
    "greedy_tilt",
    "ppo_v1",
    "ppo_v2",
    "sac_v3",
    "ppo_v3",
    "hybrid",
    "random_search",
    "simulated_annealing",
]

HYBRID_BUDGETS: tuple[int, ...] = (6, 26, 51, 96, 206)
HYBRID_EXTRA_BUDGETS: tuple[int, ...] = (20, 45, 90, 200)
CLASSICAL_BUDGET = 2000


def _compute_ue_throughput_mbps(sinr_db: np.ndarray, serving_idx: np.ndarray) -> np.ndarray:
    """Exact per-UE throughput matching ``son.kpi.compute_kpis``."""
    sinr_lin = 10.0 ** (np.asarray(sinr_db, dtype=np.float64) / 10.0)
    loads = np.maximum(np.bincount(serving_idx, minlength=NUM_CELLS)[serving_idx], 1)
    spectral_eff = np.minimum(0.6 * np.log2(1.0 + sinr_lin), 4.8)
    return (BANDWIDTH_HZ / loads) * spectral_eff / 1e6


def _apply_physical_faults(
    powers: np.ndarray,
    cell_states: list[str],
    partial_drop_db: float = 20.0,
) -> np.ndarray:
    """Enforce physical hardware fault states (failed = -100 dBm, partial = default - drop)."""
    out = np.asarray(powers, dtype=np.float32).copy()
    for idx, state in enumerate(cell_states):
        if state == "failed":
            out[idx] = FAILED_POWER_DBM
        elif state == "partial":
            out[idx] = float(DEFAULT_POWER_DBM - partial_drop_db)
    return out


def _eval_with_faults(
    gain_bank: dict[float, np.ndarray],
    tilts: np.ndarray,
    powers: np.ndarray,
    cell_states: list[str],
    partial_drop_db: float,
) -> dict[str, Any]:
    phys_powers = _apply_physical_faults(powers, cell_states, partial_drop_db)
    return compute_kpis(mix_gain_bank(gain_bank, tilts), tilts, phys_powers)


class LRUCache:
    """Simple thread-safe bounded LRU cache."""

    def __init__(self, maxsize: int = 128) -> None:
        self._maxsize = maxsize
        self._data: OrderedDict[Any, Any] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: Any) -> Any:
        with self._lock:
            if key not in self._data:
                return None
            self._data.move_to_end(key)
            return self._data[key]

    def set(self, key: Any, value: Any) -> None:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self._maxsize:
                self._data.popitem(last=False)


class SonGuiEngine:
    """Manages cached gain banks, SB3 models, and fast simulation rollouts."""

    def __init__(self) -> None:
        self._bank_cache: dict[int, tuple[dict[float, np.ndarray], np.ndarray]] = {}
        self._model_cache: dict[tuple[str, int], Any] = {}
        self._search_cache = LRUCache(maxsize=128)
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Metadata discovery
    # ------------------------------------------------------------------
    def get_metadata(self) -> dict[str, Any]:
        layouts: list[dict[str, Any]] = []
        split_groups = [
            ("test", "Test (Unseen)", GAIN_BANK_TEST_SEEDS),
            ("val", "Validation", VAL_SEEDS),
            ("train", "Train", TRAIN_SEEDS_V3),
        ]
        seen: set[int] = set()
        for split_key, split_label, seeds in split_groups:
            for s in seeds:
                s_int = int(s)
                if s_int in seen:
                    continue
                path = DATA_DIR / f"gain_bank_seed{s_int}.npz"
                if not path.exists():
                    continue
                seen.add(s_int)
                with np.load(path) as z:
                    n_ues = int(z["ue_xy_outdoor"].shape[0])
                layouts.append(
                    {
                        "seed": s_int,
                        "split": split_key,
                        "split_label": split_label,
                        "n_ues": n_ues,
                        "label": f"Seed {s_int} · {split_label} ({n_ues} UEs)",
                    }
                )

        sites_meta = []
        for s_idx, site_name in enumerate(SITES):
            sx, sy, sz = SITE_POSITIONS_CLEAN[site_name]
            sectors = []
            for sec in range(SECTORS_PER_SITE):
                cell_idx = s_idx * SECTORS_PER_SITE + sec
                sectors.append(
                    {
                        "cell_idx": cell_idx,
                        "cell_name": CELL_NAMES[cell_idx],
                        "sector_idx": sec,
                        "yaw_deg": float(SECTOR_YAWS_DEG[sec]),
                    }
                )
            sites_meta.append(
                {
                    "site_idx": s_idx,
                    "name": site_name,
                    "x": float(sx),
                    "y": float(sy),
                    "z": float(sz),
                    "sectors": sectors,
                }
            )

        available_models = [
            {
                "id": "no_action",
                "name": "No Action",
                "group": "Baselines",
                "supports_seed": False,
                "supports_budget": False,
                "default_evals": 1,
                "available": True,
                "summary": "Network left at default 10° downtilt and 40 dBm after outage.",
            },
            {
                "id": "max_power",
                "name": "Max Power (48 dBm)",
                "group": "Baselines",
                "supports_seed": False,
                "supports_budget": False,
                "default_evals": 1,
                "available": True,
                "summary": "Cranks all surviving cells to 48 dBm at fixed 10° tilt — boosts co-channel interference, barely helping SINR.",
            },
            {
                "id": "greedy_tilt",
                "name": "Greedy Tilt Search",
                "group": "Baselines",
                "supports_seed": False,
                "supports_budget": False,
                "default_evals": 81,
                "available": True,
                "summary": "Coordinate descent over the 5 antenna tilt levels (0°–20°) at fixed 40 dBm power.",
            },
            {
                "id": "ppo_v1",
                "name": "PPO v1 (Legacy Site-ID)",
                "group": "RL Policies",
                "supports_seed": False,
                "supports_budget": False,
                "default_evals": 6,
                "available": V1_PPO_PATH.exists(),
                "summary": "Original PPO agent trained only on full-site outages (site-ID observation, RLF reward).",
            },
            {
                "id": "ppo_v2",
                "name": "PPO v2 (Mask Obs)",
                "group": "RL Policies",
                "supports_seed": True,
                "supports_budget": False,
                "default_evals": 6,
                "available": any((MODELS_DIR / f"ppo_v2_seed{s}.zip").exists() for s in SEEDS),
                "summary": "36-dim failed-mask observation, continuous action space, QoS + SINR + throughput reward.",
            },
            {
                "id": "sac_v3",
                "name": "SAC v3 (Off-Policy)",
                "group": "RL Policies",
                "supports_seed": True,
                "supports_budget": False,
                "default_evals": 6,
                "available": any((MODELS_DIR / f"sac_v3_seed{s}.zip").exists() for s in SEEDS),
                "summary": "Soft Actor-Critic (150k steps, continuous actions); beats simple baselines but trails PPO v2/v3.",
            },
            {
                "id": "ppo_v3",
                "name": "PPO v3 (Best-of-5, 6 evals)",
                "group": "RL Policies",
                "supports_seed": True,
                "supports_budget": False,
                "default_evals": 6,
                "available": any((MODELS_DIR / f"ppo_v3_seed{s}.zip").exists() for s in SEEDS),
                "summary": "83-dim RF telemetry observation, discrete tilt×power actions, Best-of-5 rollout in just 6 network evaluations.",
            },
            {
                "id": "hybrid",
                "name": "Hybrid (PPO v3 + SA)",
                "group": "Hybrid RL + Search",
                "supports_seed": True,
                "supports_budget": True,
                "default_evals": 206,
                "available": any((MODELS_DIR / f"ppo_v3_seed{s}.zip").exists() for s in SEEDS),
                "summary": "Warm-starts Simulated Annealing from PPO v3's 6-eval solution — drag the budget slider to watch users recover.",
            },
            {
                "id": "random_search",
                "name": "Random Search (2,000 evals)",
                "group": "High-Budget Classical",
                "supports_seed": False,
                "supports_budget": False,
                "default_evals": CLASSICAL_BUDGET,
                "available": True,
                "summary": "Uniformly samples 2,000 tilt/power configs — beats 6-eval PPO v3 on QoS, at 333× more network evaluations.",
            },
            {
                "id": "simulated_annealing",
                "name": "Simulated Annealing (2,000 evals)",
                "group": "High-Budget Classical",
                "supports_seed": False,
                "supports_budget": False,
                "default_evals": CLASSICAL_BUDGET,
                "available": True,
                "summary": "Strongest high-budget classical optimizer (2,000 single-cell moves); gold-standard reference for optimality vs. budget.",
            },
        ]

        return {
            "layouts": layouts,
            "sites": sites_meta,
            "cell_names": list(CELL_NAMES),
            "tilt_levels": [float(t) for t in TILT_LEVELS],
            "power_levels": [float(p) for p in POWER_LEVELS_V3],
            "default_tilt_deg": float(DEFAULT_TILT_DEG),
            "default_power_dbm": float(DEFAULT_POWER_DBM),
            "thresholds": {
                "qos_sinr_db": float(QOS_SINR_DB),
                "qos_rsrp_dbm": float(QOS_RSRP_DBM),
                "rlf_sinr_db": float(RLF_SINR_DB),
                "rlf_rsrp_dbm": float(RLF_RSRP_DBM),
            },
            "agent_seeds": [int(s) for s in SEEDS],
            "hybrid_budgets": list(HYBRID_BUDGETS),
            "models": available_models,
            "map_bounds": {"min_x": -180.0, "max_x": 180.0, "min_y": -180.0, "max_y": 180.0},
        }

    # ------------------------------------------------------------------
    # Lazy loaders
    # ------------------------------------------------------------------
    def _get_bank(self, layout_seed: int) -> tuple[dict[float, np.ndarray], np.ndarray]:
        if layout_seed not in self._bank_cache:
            path = DATA_DIR / f"gain_bank_seed{layout_seed}.npz"
            if not path.exists():
                raise FileNotFoundError(f"Gain bank not found for layout seed {layout_seed}: {path}")
            bank, _ = load_gain_bank(path)
            with np.load(path) as z:
                ue_xy = np.asarray(z["ue_xy_outdoor"], dtype=np.float64)
            self._bank_cache[layout_seed] = (bank, ue_xy)
        return self._bank_cache[layout_seed]

    def _get_model(self, family: str, agent_seed: int) -> Any:
        key = (family, int(agent_seed))
        with self._lock:
            if key in self._model_cache:
                return self._model_cache[key]

        ppo_custom = {
            "learning_rate": 0.0,
            "lr_schedule": lambda _: 0.0,
            "clip_range": lambda _: 0.2,
        }
        sac_custom = {
            "learning_rate": 0.0,
            "lr_schedule": lambda _: 0.0,
        }

        if family == "ppo_v1":
            model = PPO.load(V1_PPO_PATH, device="cpu", custom_objects=ppo_custom)
        elif family == "ppo_v2":
            model = PPO.load(MODELS_DIR / f"ppo_v2_seed{agent_seed}.zip", device="cpu", custom_objects=ppo_custom)
        elif family == "sac_v3":
            model = SAC.load(MODELS_DIR / f"sac_v3_seed{agent_seed}.zip", device="cpu", custom_objects=sac_custom)
        elif family == "ppo_v3":
            model = PPO.load(MODELS_DIR / f"ppo_v3_seed{agent_seed}.zip", device="cpu", custom_objects=ppo_custom)
        else:
            raise ValueError(f"Unknown model family: {family}")

        with self._lock:
            self._model_cache[key] = model
        return model

    # ------------------------------------------------------------------
    # Controller implementations (all return kpi dict + eval count)
    # ------------------------------------------------------------------
    def _run_greedy_tilt(
        self,
        bank: dict[float, np.ndarray],
        control_mask: np.ndarray,
        cell_states: list[str],
        partial_drop_db: float,
        passes: int = 2,
    ) -> tuple[dict[str, Any], int]:
        tilts = np.full(NUM_CELLS, DEFAULT_TILT_DEG, dtype=np.float32)
        powers = _apply_physical_faults(
            np.full(NUM_CELLS, DEFAULT_POWER_DBM, dtype=np.float32),
            cell_states,
            partial_drop_db,
        )
        best_kpi = compute_kpis(mix_gain_bank(bank, tilts), tilts, powers)
        best_sc = _score(best_kpi)
        evals = 1
        for _ in range(passes):
            for j in range(NUM_CELLS):
                if control_mask[j]:
                    continue
                best_t = float(tilts[j])
                for t_val in TILT_LEVELS:
                    cand = tilts.copy()
                    cand[j] = float(t_val)
                    kpi = compute_kpis(mix_gain_bank(bank, cand), cand, powers)
                    evals += 1
                    sc = _score(kpi)
                    if sc < best_sc:
                        best_sc = sc
                        best_t = float(t_val)
                        best_kpi = kpi
                tilts[j] = best_t
        return best_kpi, evals

    def _run_ppo_v1(
        self,
        bank: dict[float, np.ndarray],
        control_mask: np.ndarray,
        cell_states: list[str],
        partial_drop_db: float,
    ) -> tuple[dict[str, Any], int]:
        model = self._get_model("ppo_v1", 0)
        tilt_levels = np.asarray(TILT_LEVELS, dtype=np.float32)
        tilts = np.full(NUM_CELLS, DEFAULT_TILT_DEG, dtype=np.float32)
        powers = _apply_physical_faults(
            np.full(NUM_CELLS, DEFAULT_POWER_DBM, dtype=np.float32),
            cell_states,
            partial_drop_db,
        )
        failed_indices = np.where(control_mask)[0]
        site_id = int(failed_indices[0] // SECTORS_PER_SITE) if len(failed_indices) > 0 else 0

        kpi = compute_kpis(mix_gain_bank(bank, tilts), tilts, powers)
        obs_powers = powers.copy()
        obs_powers[control_mask] = FAILED_POWER_DBM
        for _ in range(5):
            obs = np.concatenate(
                [
                    np.array([float(site_id)], dtype=np.float32),
                    tilts,
                    obs_powers,
                    kpi["cell_rlf_ratios"],
                ]
            )
            act, _ = model.predict(obs, deterministic=True)
            act = np.clip(act, -1.0, 1.0)
            t_idx = np.round((act[:NUM_CELLS] + 1.0) / 2.0 * (len(tilt_levels) - 1)).astype(int)
            tilts = tilt_levels[t_idx]
            raw_powers = POWER_MIN_DBM + (act[NUM_CELLS:] + 1.0) / 2.0 * (POWER_MAX_DBM - POWER_MIN_DBM)
            obs_powers = raw_powers.copy()
            obs_powers[control_mask] = FAILED_POWER_DBM
            powers = _apply_physical_faults(raw_powers, cell_states, partial_drop_db)
            kpi = compute_kpis(mix_gain_bank(bank, tilts), tilts, powers)
        return kpi, 6

    def _run_v2_or_sac(
        self,
        family: str,
        agent_seed: int,
        bank: dict[float, np.ndarray],
        control_mask: np.ndarray,
        cell_states: list[str],
        partial_drop_db: float,
    ) -> tuple[dict[str, Any], int]:
        model = self._get_model(family, agent_seed)
        has_partial = any(s == "partial" for s in cell_states)
        if not has_partial:
            env = SonCompensationEnv([bank])
            obs, _ = env.reset(options={"bank_idx": 0, "failed_mask": control_mask})
            for _ in range(env.max_steps):
                act, _ = model.predict(obs, deterministic=True)
                obs, _, _, _, _ = env.step(act)
            return _eval_with_faults(bank, env.tilts, env.powers, cell_states, partial_drop_db), 6

        # With partial faults: keep physical power at default - drop while agent sees control_mask
        tilt_levels = np.asarray(TILT_LEVELS, dtype=np.float32)
        tilts = np.full(NUM_CELLS, DEFAULT_TILT_DEG, dtype=np.float32)
        obs_powers = np.full(NUM_CELLS, DEFAULT_POWER_DBM, dtype=np.float32)
        obs_powers[control_mask] = FAILED_POWER_DBM
        kpi = _eval_with_faults(bank, tilts, obs_powers, cell_states, partial_drop_db)
        for _ in range(5):
            obs = np.concatenate(
                [
                    control_mask.astype(np.float32),
                    np.clip(tilts / 20.0, 0.0, 1.0).astype(np.float32),
                    np.where(
                        control_mask,
                        -1.0,
                        np.clip((obs_powers - POWER_MIN_DBM) / (POWER_MAX_DBM - POWER_MIN_DBM), 0.0, 1.0),
                    ).astype(np.float32),
                    np.clip(kpi["cell_qos_ratios"], 0.0, 1.0).astype(np.float32),
                ]
            )
            act, _ = model.predict(obs, deterministic=True)
            act = np.clip(act, -1.0, 1.0)
            t_idx = np.round((act[:NUM_CELLS] + 1.0) / 2.0 * (len(tilt_levels) - 1)).astype(int)
            tilts = tilt_levels[t_idx]
            raw_powers = POWER_MIN_DBM + (act[NUM_CELLS:] + 1.0) / 2.0 * (POWER_MAX_DBM - POWER_MIN_DBM)
            obs_powers = raw_powers.copy()
            obs_powers[control_mask] = FAILED_POWER_DBM
            kpi = _eval_with_faults(bank, tilts, raw_powers, cell_states, partial_drop_db)
        return kpi, 6

    def _run_ppo_v3_best5(
        self,
        agent_seed: int,
        bank: dict[float, np.ndarray],
        control_mask: np.ndarray,
        cell_states: list[str],
        partial_drop_db: float,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], int]:
        """Run PPO v3 (reward='b', 5 steps) and return (best_kpi, step_trace, 6)."""
        model = self._get_model("ppo_v3", agent_seed)
        has_partial = any(s == "partial" for s in cell_states)
        env = SonCompensationEnvV3([bank], max_steps=5, reward="b")
        obs, _ = env.reset(
            options={
                "bank_idx": 0,
                "failed_mask": control_mask,
                "physical_failed_mask": control_mask,
            }
        )

        # If there are partial faults, re-evaluate KPIs physically at each step
        best_kpi = _eval_with_faults(
            bank,
            np.full(NUM_CELLS, DEFAULT_TILT_DEG, dtype=np.float32),
            np.full(NUM_CELLS, DEFAULT_POWER_DBM, dtype=np.float32),
            cell_states,
            partial_drop_db,
        )
        best_score = _score(best_kpi)
        best_step = 0
        trace = [
            {
                "step": 0,
                "qos_outage_pct": round(float(best_kpi["qos_outage_pct"]), 2),
                "mean_sinr_db": round(float(best_kpi["mean_sinr_db"]), 2),
                "throughput_mbps": round(float(best_kpi["throughput_mbps"]), 2),
            }
        ]

        for step_idx in range(1, env.max_steps + 1):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, _, _, _ = env.step(action)
            step_kpi = _eval_with_faults(bank, env.tilts, env.powers, cell_states, partial_drop_db)
            trace.append(
                {
                    "step": step_idx,
                    "qos_outage_pct": round(float(step_kpi["qos_outage_pct"]), 2),
                    "mean_sinr_db": round(float(step_kpi["mean_sinr_db"]), 2),
                    "throughput_mbps": round(float(step_kpi["throughput_mbps"]), 2),
                }
            )
            sc = _score(step_kpi)
            if sc < best_score:
                best_score = sc
                best_kpi = step_kpi
                best_step = step_idx

        if not has_partial:
            # Match env.best_snapshot() exact selection logic
            snap = env.best_snapshot()
            best_kpi = snap["kpi"]

        for entry in trace:
            entry["is_best"] = entry["step"] == best_step
        return best_kpi, trace, 6

    def _run_hybrid_checkpoints(
        self,
        layout_seed: int,
        agent_seed: int,
        bank: dict[float, np.ndarray],
        control_mask: np.ndarray,
        cell_states: list[str],
        partial_drop_db: float,
    ) -> dict[int, dict[str, Any]]:
        """Run PPO v3 + SA up to 206 total evals, caching full KPI dict at every slider budget."""
        cache_key = ("hybrid", layout_seed, tuple(cell_states), float(partial_drop_db), agent_seed)
        cached = self._search_cache.get(cache_key)
        if cached is not None:
            return cached

        best_ppo_kpi, _, _ = self._run_ppo_v3_best5(
            agent_seed, bank, control_mask, cell_states, partial_drop_db
        )
        snapshots: dict[int, dict[str, Any]] = {6: best_ppo_kpi}

        healthy = np.where(~control_mask)[0]
        if len(healthy) == 0:
            for b in HYBRID_BUDGETS:
                snapshots[b] = best_ppo_kpi
            self._search_cache.set(cache_key, snapshots)
            return snapshots

        max_extra = max(HYBRID_EXTRA_BUDGETS)
        extra_set = set(HYBRID_EXTRA_BUDGETS)
        rng = np.random.default_rng(layout_seed + int(agent_seed))

        cur_tilts = np.asarray(best_ppo_kpi["tilts"], dtype=np.float32).copy()
        cur_powers = _apply_physical_faults(best_ppo_kpi["powers"], cell_states, partial_drop_db)
        cur_kpi = compute_kpis(mix_gain_bank(bank, cur_tilts), cur_tilts, cur_powers)
        best_kpi = cur_kpi
        best_sc = _score(cur_kpi)

        t0, t_end = 1.0, 0.01
        for step in range(2, max_extra + 1):
            temp = t0 * (t_end / t0) ** ((step - 1) / max(max_extra - 1, 1))
            j = int(healthy[rng.integers(0, len(healthy))])
            cand_tilts = cur_tilts.copy()
            cand_powers = cur_powers.copy()
            if rng.random() < 0.5:
                cand_tilts[j] = float(TILT_LEVELS[rng.integers(0, len(TILT_LEVELS))])
            else:
                cand_powers[j] = float(POWER_LEVELS[rng.integers(0, len(POWER_LEVELS))])
            cand_powers = _apply_physical_faults(cand_powers, cell_states, partial_drop_db)
            kpi = compute_kpis(mix_gain_bank(bank, cand_tilts), cand_tilts, cand_powers)
            delta = float(kpi["qos_outage_pct"]) - float(cur_kpi["qos_outage_pct"])
            if delta <= 0.0 or rng.random() < float(np.exp(-delta / max(temp, 1e-9))):
                cur_tilts, cur_powers, cur_kpi = cand_tilts, cand_powers, kpi
            sc = _score(kpi)
            if sc < best_sc:
                best_sc = sc
                best_kpi = kpi
            if step in extra_set:
                snapshots[6 + step] = best_kpi

        self._search_cache.set(cache_key, snapshots)
        return snapshots

    def _run_random_search(
        self,
        layout_seed: int,
        bank: dict[float, np.ndarray],
        control_mask: np.ndarray,
        cell_states: list[str],
        partial_drop_db: float,
        budget: int = CLASSICAL_BUDGET,
    ) -> tuple[dict[str, Any], int]:
        cache_key = ("random_search", layout_seed, tuple(cell_states), float(partial_drop_db), budget)
        cached = self._search_cache.get(cache_key)
        if cached is not None:
            return cached, budget

        rng = np.random.default_rng(layout_seed)
        tilt_arr = np.asarray(TILT_LEVELS, dtype=np.float32)
        best_kpi = None
        best_sc = (float("inf"), float("inf"))
        for _ in range(budget):
            tilts = tilt_arr[rng.integers(0, len(tilt_arr), size=NUM_CELLS)]
            powers = rng.uniform(POWER_MIN_DBM, POWER_MAX_DBM, size=NUM_CELLS).astype(np.float32)
            powers = _apply_physical_faults(powers, cell_states, partial_drop_db)
            kpi = compute_kpis(mix_gain_bank(bank, tilts), tilts, powers)
            sc = _score(kpi)
            if sc < best_sc:
                best_sc = sc
                best_kpi = kpi
        assert best_kpi is not None
        self._search_cache.set(cache_key, best_kpi)
        return best_kpi, budget

    def _run_simulated_annealing(
        self,
        layout_seed: int,
        bank: dict[float, np.ndarray],
        control_mask: np.ndarray,
        cell_states: list[str],
        partial_drop_db: float,
        budget: int = CLASSICAL_BUDGET,
    ) -> tuple[dict[str, Any], int]:
        cache_key = ("simulated_annealing", layout_seed, tuple(cell_states), float(partial_drop_db), budget)
        cached = self._search_cache.get(cache_key)
        if cached is not None:
            return cached, budget

        healthy = np.where(~control_mask)[0]
        cur_tilts = np.full(NUM_CELLS, DEFAULT_TILT_DEG, dtype=np.float32)
        cur_powers = _apply_physical_faults(
            np.full(NUM_CELLS, DEFAULT_POWER_DBM, dtype=np.float32),
            cell_states,
            partial_drop_db,
        )
        cur_kpi = compute_kpis(mix_gain_bank(bank, cur_tilts), cur_tilts, cur_powers)
        if len(healthy) == 0:
            self._search_cache.set(cache_key, cur_kpi)
            return cur_kpi, 1

        best_kpi = cur_kpi
        best_sc = _score(cur_kpi)
        rng = np.random.default_rng(layout_seed)
        t0, t_end = 1.0, 0.01
        for step in range(2, budget + 1):
            temp = t0 * (t_end / t0) ** ((step - 1) / max(budget - 1, 1))
            j = int(healthy[rng.integers(0, len(healthy))])
            cand_tilts = cur_tilts.copy()
            cand_powers = cur_powers.copy()
            if rng.random() < 0.5:
                cand_tilts[j] = float(TILT_LEVELS[rng.integers(0, len(TILT_LEVELS))])
            else:
                cand_powers[j] = float(POWER_LEVELS[rng.integers(0, len(POWER_LEVELS))])
            cand_powers = _apply_physical_faults(cand_powers, cell_states, partial_drop_db)
            kpi = compute_kpis(mix_gain_bank(bank, cand_tilts), cand_tilts, cand_powers)
            delta = float(kpi["qos_outage_pct"]) - float(cur_kpi["qos_outage_pct"])
            if delta <= 0.0 or rng.random() < float(np.exp(-delta / max(temp, 1e-9))):
                cur_tilts, cur_powers, cur_kpi = cand_tilts, cand_powers, kpi
            sc = _score(kpi)
            if sc < best_sc:
                best_sc = sc
                best_kpi = kpi

        self._search_cache.set(cache_key, best_kpi)
        return best_kpi, budget

    # ------------------------------------------------------------------
    # Main simulation entry point
    # ------------------------------------------------------------------
    def simulate(
        self,
        layout_seed: int,
        cell_states: list[str],
        model_id: str,
        agent_seed: int = 42,
        hybrid_budget: int = 206,
        partial_drop_db: float = 20.0,
    ) -> dict[str, Any]:
        if len(cell_states) != NUM_CELLS:
            raise ValueError(f"Expected {NUM_CELLS} cell states, got {len(cell_states)}")
        for st in cell_states:
            if st not in ("healthy", "failed", "partial"):
                raise ValueError(f"Invalid cell state: {st!r}")

        bank, ue_xy = self._get_bank(layout_seed)
        control_mask = np.array([s != "healthy" for s in cell_states], dtype=bool)
        has_fault = bool(np.any(control_mask))

        # Reference 1: Healthy network (all 9 cells at default 10° / 40 dBm)
        default_tilts = np.full(NUM_CELLS, DEFAULT_TILT_DEG, dtype=np.float32)
        default_powers = np.full(NUM_CELLS, DEFAULT_POWER_DBM, dtype=np.float32)
        kpi_healthy = compute_kpis(mix_gain_bank(bank, default_tilts), default_tilts, default_powers)

        # Reference 2: Outage with No Action (before compensation)
        kpi_before = _eval_with_faults(bank, default_tilts, default_powers, cell_states, partial_drop_db)

        # Execute selected controller
        t0 = time.perf_counter()
        ppo_trace: list[dict[str, Any]] | None = None
        hybrid_curve: list[dict[str, Any]] | None = None
        n_evals = 1

        if not has_fault or model_id == "no_action":
            kpi_after = kpi_before
            n_evals = 1
        elif model_id == "max_power":
            max_p = np.full(NUM_CELLS, POWER_MAX_DBM, dtype=np.float32)
            kpi_after = _eval_with_faults(bank, default_tilts, max_p, cell_states, partial_drop_db)
            n_evals = 1
        elif model_id == "greedy_tilt":
            kpi_after, n_evals = self._run_greedy_tilt(bank, control_mask, cell_states, partial_drop_db)
        elif model_id == "ppo_v1":
            kpi_after, n_evals = self._run_ppo_v1(bank, control_mask, cell_states, partial_drop_db)
        elif model_id in ("ppo_v2", "sac_v3"):
            kpi_after, n_evals = self._run_v2_or_sac(
                model_id, agent_seed, bank, control_mask, cell_states, partial_drop_db
            )
        elif model_id == "ppo_v3":
            kpi_after, ppo_trace, n_evals = self._run_ppo_v3_best5(
                agent_seed, bank, control_mask, cell_states, partial_drop_db
            )
        elif model_id == "hybrid":
            if hybrid_budget not in HYBRID_BUDGETS:
                hybrid_budget = min(HYBRID_BUDGETS, key=lambda b: abs(b - hybrid_budget))
            snaps = self._run_hybrid_checkpoints(
                layout_seed, agent_seed, bank, control_mask, cell_states, partial_drop_db
            )
            kpi_after = snaps[hybrid_budget]
            n_evals = int(hybrid_budget)
            hybrid_curve = [
                {
                    "budget": int(b),
                    "qos_outage_pct": round(float(snaps[b]["qos_outage_pct"]), 2),
                    "mean_sinr_db": round(float(snaps[b]["mean_sinr_db"]), 2),
                    "throughput_mbps": round(float(snaps[b]["throughput_mbps"]), 2),
                }
                for b in HYBRID_BUDGETS
            ]
        elif model_id == "random_search":
            kpi_after, n_evals = self._run_random_search(
                layout_seed, bank, control_mask, cell_states, partial_drop_db
            )
        elif model_id == "simulated_annealing":
            kpi_after, n_evals = self._run_simulated_annealing(
                layout_seed, bank, control_mask, cell_states, partial_drop_db
            )
        else:
            raise ValueError(f"Unsupported model_id: {model_id!r}")

        compute_ms = (time.perf_counter() - t0) * 1000.0

        # Build per-UE telemetry
        sinr_b = np.asarray(kpi_before["sinr_db"], dtype=np.float64)
        rsrp_b = np.asarray(kpi_before["serving_rsrp_dbm"], dtype=np.float64)
        srv_b = np.asarray(kpi_before["serving_idx"], dtype=np.int32)
        tp_b = _compute_ue_throughput_mbps(sinr_b, srv_b)

        sinr_a = np.asarray(kpi_after["sinr_db"], dtype=np.float64)
        rsrp_a = np.asarray(kpi_after["serving_rsrp_dbm"], dtype=np.float64)
        srv_a = np.asarray(kpi_after["serving_idx"], dtype=np.int32)
        tp_a = _compute_ue_throughput_mbps(sinr_a, srv_a)

        qos_b = (sinr_b < QOS_SINR_DB) | (rsrp_b < QOS_RSRP_DBM)
        qos_a = (sinr_a < QOS_SINR_DB) | (rsrp_a < QOS_RSRP_DBM)

        ues = []
        counts = {"healthy": 0, "outage": 0, "rescued": 0, "regressed": 0, "handed_over": 0}
        for i in range(len(ue_xy)):
            if not qos_b[i] and not qos_a[i]:
                status = "healthy"
            elif qos_b[i] and not qos_a[i]:
                status = "rescued"
            elif not qos_b[i] and qos_a[i]:
                status = "regressed"
            else:
                status = "outage"
            counts[status] += 1
            handed_over = bool(srv_b[i] != srv_a[i])
            if handed_over:
                counts["handed_over"] += 1
            ues.append(
                {
                    "id": i,
                    "x": round(float(ue_xy[i, 0]), 2),
                    "y": round(float(ue_xy[i, 1]), 2),
                    "status": status,
                    "handed_over": handed_over,
                    "before": {
                        "sinr_db": round(float(sinr_b[i]), 2),
                        "rsrp_dbm": round(float(rsrp_b[i]), 2),
                        "tp_mbps": round(float(tp_b[i]), 2),
                        "serving_cell": int(srv_b[i]),
                        "serving_name": CELL_NAMES[int(srv_b[i])],
                        "in_outage": bool(qos_b[i]),
                    },
                    "after": {
                        "sinr_db": round(float(sinr_a[i]), 2),
                        "rsrp_dbm": round(float(rsrp_a[i]), 2),
                        "tp_mbps": round(float(tp_a[i]), 2),
                        "serving_cell": int(srv_a[i]),
                        "serving_name": CELL_NAMES[int(srv_a[i])],
                        "in_outage": bool(qos_a[i]),
                    },
                }
            )

        # Build per-cell RF telemetry
        cells = []
        for j in range(NUM_CELLS):
            s_idx = j // SECTORS_PER_SITE
            sec_idx = j % SECTORS_PER_SITE
            cells.append(
                {
                    "cell_idx": j,
                    "cell_name": CELL_NAMES[j],
                    "site_idx": s_idx,
                    "site_name": SITES[s_idx],
                    "sector_idx": sec_idx,
                    "yaw_deg": float(SECTOR_YAWS_DEG[sec_idx]),
                    "fault_state": cell_states[j],
                    "tilt_before": round(float(kpi_before["tilts"][j]), 1),
                    "tilt_after": round(float(kpi_after["tilts"][j]), 1),
                    "power_before": round(float(kpi_before["powers"][j]), 1),
                    "power_after": round(float(kpi_after["powers"][j]), 1),
                    "load_before": int(kpi_before["cell_loads"][j]),
                    "load_after": int(kpi_after["cell_loads"][j]),
                    "mean_sinr_before": round(float(kpi_before["cell_mean_sinr_db"][j]), 2),
                    "mean_sinr_after": round(float(kpi_after["cell_mean_sinr_db"][j]), 2),
                    "mean_rsrp_before": round(float(kpi_before["cell_mean_rsrp_dbm"][j]), 2),
                    "mean_rsrp_after": round(float(kpi_after["cell_mean_rsrp_dbm"][j]), 2),
                    "qos_ratio_before": round(float(kpi_before["cell_qos_ratios"][j]) * 100.0, 1),
                    "qos_ratio_after": round(float(kpi_after["cell_qos_ratios"][j]) * 100.0, 1),
                }
            )

        def _pack_summary(k: dict[str, Any]) -> dict[str, float]:
            return {
                "qos_outage_pct": round(float(k["qos_outage_pct"]), 2),
                "rlf_pct": round(float(k["rlf_pct"]), 2),
                "mean_sinr_db": round(float(k["mean_sinr_db"]), 2),
                "p05_sinr_db": round(float(k["p05_sinr_db"]), 2),
                "p50_sinr_db": round(float(k["p50_sinr_db"]), 2),
                "mean_rsrp_dbm": round(float(k["mean_rsrp_dbm"]), 2),
                "throughput_mbps": round(float(k["throughput_mbps"]), 2),
            }

        return {
            "layout_seed": int(layout_seed),
            "model_id": model_id,
            "agent_seed": int(agent_seed),
            "hybrid_budget": int(hybrid_budget) if model_id == "hybrid" else None,
            "partial_drop_db": float(partial_drop_db),
            "has_fault": has_fault,
            "n_ues": int(len(ue_xy)),
            "n_evaluations": int(n_evals),
            "compute_ms": round(float(compute_ms), 2),
            "counts": counts,
            "summary": {
                "healthy_ref": _pack_summary(kpi_healthy),
                "before": _pack_summary(kpi_before),
                "after": _pack_summary(kpi_after),
            },
            "ues": ues,
            "cells": cells,
            "ppo_trace": ppo_trace,
            "hybrid_curve": hybrid_curve,
        }
