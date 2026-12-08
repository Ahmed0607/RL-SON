"""Read-only simulation, Detector v3 closed-loop, and benchmark engine for the 5G SON NOC GUI.

Never writes to data/, models/, or results/. All KPI math comes directly from
``son.kpi``, Detector v3 comes from ``son.detector_v3``, and all models are
loaded lazily from ``models/``.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO, SAC

from son.baselines import POWER_LEVELS, _score
from son.config import (
    BANDWIDTH_HZ,
    CELL_NAMES,
    DATA_DIR,
    DEFAULT_POWER_DBM,
    DEFAULT_TILT_DEG,
    FAILED_POWER_DBM,
    FIGURES_DIR,
    GAIN_BANK_TEST_SEEDS,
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
    TABLES_DIR,
    TILT_LEVELS,
    TRAIN_SEEDS_V3,
    V1_PPO_PATH,
    VAL_SEEDS,
)
from son.detector_v3 import CLASS_NAMES as DETECTOR_V3_CLASSES
from son.detector_v3 import control_mask_v3, predict_statuses_v3
from son.envs import SonCompensationEnv
from son.envs_v3 import POWER_LEVELS_V3, SonCompensationEnvV3
from son.gain_bank import load_gain_bank
from son.kpi import compute_kpis, mix_gain_bank

CellFaultState = Literal["healthy", "failed", "partial"]
MaskSource = Literal["oracle", "detector_v3"]
ScenarioMode = Literal[
    "custom",
    "healthy",
    "single_cell",
    "full_site",
    "double_cell",
    "partial",
    "all_sites",
    "all_cells",
]
ModelName = Literal[
    "no_action",
    "manual",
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

PPO_BUDGETS: tuple[int, ...] = (6, 26, 51, 101, 200)
HYBRID_BUDGETS: tuple[int, ...] = (6, 26, 51, 96, 206, 506, 1030)
HYBRID_BASE_EXTRA_BUDGETS: tuple[int, ...] = (20, 45, 90, 200)
HYBRID_EXTENDED_EXTRA: dict[int, int] = {506: 500, 1030: 1024}
CLASSICAL_BUDGET = 2000
CLASSICAL_CURVE_CHECKPOINTS: tuple[int, ...] = (1, 6, 10, 26, 51, 100, 206, 506, 1030, 2000)
DETECTOR_V3_PATH = MODELS_DIR / "fault_detector_v3.pkl"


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


def _subset_gain_bank(
    bank: dict[float, np.ndarray],
    ue_xy: np.ndarray,
    layout_seed: int,
    ue_density_pct: int,
) -> tuple[dict[float, np.ndarray], np.ndarray, np.ndarray]:
    """Deterministic UE subsampling matching Phase P stress-test convention."""
    n_total = len(ue_xy)
    if ue_density_pct >= 100:
        idx = np.arange(n_total, dtype=np.int64)
        return bank, ue_xy, idx
    k = max(1, int(round(n_total * (ue_density_pct / 100.0))))
    rng = np.random.default_rng(5000 + int(layout_seed) + int(ue_density_pct))
    idx = np.sort(rng.choice(n_total, size=k, replace=False)).astype(np.int64)
    sub_bank = {t: arr[idx] for t, arr in bank.items()}
    return sub_bank, ue_xy[idx], idx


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
    """Manages cached gain banks, SB3 models, Detector v3, and frozen benchmarks."""

    def __init__(self) -> None:
        self._bank_cache: dict[int, tuple[dict[float, np.ndarray], np.ndarray]] = {}
        self._model_cache: dict[tuple[str, int], Any] = {}
        self._detector_v3: dict[str, Any] | None = None
        self._benchmarks_cache: dict[str, Any] | None = None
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
                "group": "Baselines & Manual",
                "supports_seed": False,
                "supports_budget": False,
                "default_evals": 1,
                "available": True,
                "summary": "Network left at default 10° downtilt and 40 dBm (baseline reference).",
            },
            {
                "id": "manual",
                "name": "Manual Sandbox (Beat the AI)",
                "group": "Baselines & Manual",
                "supports_seed": False,
                "supports_budget": False,
                "default_evals": 1,
                "available": True,
                "summary": "Tune every surviving cell's antenna tilt (0°–20°) and Tx power (34–48 dBm) individually by hand to test RF physics or try to beat PPO/SA.",
            },
            {
                "id": "max_power",
                "name": "Max Power (48 dBm)",
                "group": "Baselines & Manual",
                "supports_seed": False,
                "supports_budget": False,
                "default_evals": 1,
                "available": True,
                "summary": "Cranks all active cells to 48 dBm at fixed 10° tilt — boosts co-channel interference, barely helping SINR.",
            },
            {
                "id": "greedy_tilt",
                "name": "Greedy Tilt Search",
                "group": "Baselines & Manual",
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
                "name": "PPO v3 (Best-of-N, 6–200)",
                "group": "RL Policies",
                "supports_seed": True,
                "supports_budget": False,
                "supports_ppo_budget": True,
                "default_evals": 6,
                "available": any((MODELS_DIR / f"ppo_v3_seed{s}.zip").exists() for s in SEEDS),
                "summary": "83-dim RF telemetry observation & discrete tilt×power actions. 6 evals = frozen deterministic Best-of-5; drag up to 200 evals to test multi-rollout stochastic PPO policy sampling!",
            },
            {
                "id": "hybrid",
                "name": "Hybrid (PPO v3 + SA)",
                "group": "Hybrid RL + Search",
                "supports_seed": True,
                "supports_budget": True,
                "supports_ppo_budget": False,
                "default_evals": 206,
                "available": any((MODELS_DIR / f"ppo_v3_seed{s}.zip").exists() for s in SEEDS),
                "summary": "Warm-starts Simulated Annealing from PPO v3's 6-eval solution — drag the budget slider from 6 up to 1,030 evals to watch users recover.",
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
            "power_min_dbm": float(POWER_MIN_DBM),
            "power_max_dbm": float(POWER_MAX_DBM),
            "default_tilt_deg": float(DEFAULT_TILT_DEG),
            "default_power_dbm": float(DEFAULT_POWER_DBM),
            "thresholds": {
                "qos_sinr_db": float(QOS_SINR_DB),
                "qos_rsrp_dbm": float(QOS_RSRP_DBM),
                "rlf_sinr_db": float(RLF_SINR_DB),
                "rlf_rsrp_dbm": float(RLF_RSRP_DBM),
            },
            "agent_seeds": [int(s) for s in SEEDS],
            "ppo_budgets": list(PPO_BUDGETS),
            "hybrid_budgets": list(HYBRID_BUDGETS),
            "detector_v3_available": DETECTOR_V3_PATH.exists(),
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

    def _get_detector_v3(self) -> dict[str, Any]:
        with self._lock:
            if self._detector_v3 is None:
                if not DETECTOR_V3_PATH.exists():
                    raise FileNotFoundError(f"Detector v3 model not found: {DETECTOR_V3_PATH}")
                self._detector_v3 = joblib.load(DETECTOR_V3_PATH)
            return self._detector_v3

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
    # Detector v3 inference
    # ------------------------------------------------------------------
    def _run_detector_v3(
        self,
        kpi_healthy: dict[str, Any],
        kpi_before: dict[str, Any],
        cell_states: list[str],
        noise_db: float,
        noise_seed: int,
    ) -> tuple[dict[str, Any], np.ndarray]:
        t0 = time.perf_counter()
        detector_bundle = self._get_detector_v3()

        kpi_meas = kpi_before
        if noise_db > 0.0:
            rng = np.random.default_rng(int(noise_seed))
            kpi_meas = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in kpi_before.items()}
            kpi_meas["cell_mean_rsrp_dbm"] = np.asarray(
                kpi_meas["cell_mean_rsrp_dbm"], dtype=np.float32
            ) + rng.normal(0.0, noise_db, size=NUM_CELLS).astype(np.float32)
            kpi_meas["cell_mean_sinr_db"] = np.asarray(
                kpi_meas["cell_mean_sinr_db"], dtype=np.float32
            ) + rng.normal(0.0, noise_db, size=NUM_CELLS).astype(np.float32)

        statuses, pred_failed_mask = predict_statuses_v3(
            detector_bundle, kpi_meas, baseline_kpi=kpi_healthy
        )
        ctrl_mask = control_mask_v3(statuses)
        det_ms = (time.perf_counter() - t0) * 1000.0

        true_failed_mask = np.array([s == "failed" for s in cell_states], dtype=bool)
        true_ctrl_mask = np.array([s != "healthy" for s in cell_states], dtype=bool)
        pred_names = [DETECTOR_V3_CLASSES[int(c)] for c in statuses]

        diag = {
            "noise_db": round(float(noise_db), 2),
            "detector_ms": round(float(det_ms), 2),
            "pred_classes": pred_names,
            "true_classes": list(cell_states),
            "pred_failed_mask": [bool(x) for x in pred_failed_mask],
            "control_mask": [bool(x) for x in ctrl_mask],
            "true_control_mask": [bool(x) for x in true_ctrl_mask],
            "control_mask_exact": bool(np.array_equal(ctrl_mask, true_ctrl_mask)),
            "failed_mask_exact": bool(np.array_equal(pred_failed_mask, true_failed_mask)),
            "n_false_alarms": int(np.sum(ctrl_mask & ~true_ctrl_mask)),
            "n_missed": int(np.sum(~ctrl_mask & true_ctrl_mask)),
        }
        return diag, ctrl_mask

    # ------------------------------------------------------------------
    # Controller implementations (all work even when control_mask is all False!)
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
        true_failed = np.array([s == "failed" for s in cell_states], dtype=bool)
        if not has_partial and np.array_equal(control_mask, true_failed):
            env = SonCompensationEnv([bank])
            obs, _ = env.reset(options={"bank_idx": 0, "failed_mask": control_mask})
            for _ in range(env.max_steps):
                act, _ = model.predict(obs, deterministic=True)
                obs, _, _, _, _ = env.step(act)
            return _eval_with_faults(bank, env.tilts, env.powers, cell_states, partial_drop_db), 6

        # General path: supports partial faults & detector-predicted control masks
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

    def _run_ppo_v3_rollout(
        self,
        agent_seed: int,
        bank: dict[float, np.ndarray],
        control_mask: np.ndarray,
        cell_states: list[str],
        partial_drop_db: float,
        selected_step: int | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], int, int]:
        """Run PPO v3 (reward='b', 5 steps).

        Returns ``(chosen_kpi, step_trace, best_step, n_evals)``.
        If ``selected_step`` is ``None``, returns Best-of-5; otherwise returns
        the exact snapshot at ``selected_step`` (0..5) for step-by-step scrubbing.
        """
        model = self._get_model("ppo_v3", agent_seed)
        phys_failed = np.array([s == "failed" for s in cell_states], dtype=bool)
        env = SonCompensationEnvV3([bank], max_steps=5, reward="b")
        obs, _ = env.reset(
            options={
                "bank_idx": 0,
                "failed_mask": control_mask,
                "physical_failed_mask": phys_failed,
            }
        )

        step_kpis: list[dict[str, Any]] = []
        init_kpi = _eval_with_faults(
            bank,
            np.full(NUM_CELLS, DEFAULT_TILT_DEG, dtype=np.float32),
            np.full(NUM_CELLS, DEFAULT_POWER_DBM, dtype=np.float32),
            cell_states,
            partial_drop_db,
        )
        step_kpis.append(init_kpi)
        best_kpi = init_kpi
        best_score = _score(init_kpi)
        best_step = 0

        for step_idx in range(1, env.max_steps + 1):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, _, _, _ = env.step(action)
            step_kpi = _eval_with_faults(bank, env.tilts, env.powers, cell_states, partial_drop_db)
            step_kpis.append(step_kpi)
            sc = _score(step_kpi)
            if sc < best_score:
                best_score = sc
                best_kpi = step_kpi
                best_step = step_idx

        trace = [
            {
                "step": idx,
                "qos_outage_pct": round(float(k["qos_outage_pct"]), 2),
                "mean_sinr_db": round(float(k["mean_sinr_db"]), 2),
                "throughput_mbps": round(float(k["throughput_mbps"]), 2),
                "is_best": idx == best_step,
            }
            for idx, k in enumerate(step_kpis)
        ]

        if selected_step is not None and 0 <= int(selected_step) < len(step_kpis):
            chosen_kpi = step_kpis[int(selected_step)]
            n_evals = int(selected_step) + 1
        else:
            chosen_kpi = best_kpi
            n_evals = 6

        return chosen_kpi, trace, best_step, n_evals

    def _run_ppo_v3_budget_checkpoints(
        self,
        layout_seed: int,
        agent_seed: int,
        bank: dict[float, np.ndarray],
        control_mask: np.ndarray,
        cell_states: list[str],
        partial_drop_db: float,
        ue_density_pct: int,
    ) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]], int]:
        """Run PPO v3 Best-of-N across budgets (6 -> 26 -> 51 -> 101 -> 200 evals).

        Eval 1..6 is the exact frozen deterministic 5-step rollout (Best-of-5).
        Evals 7..200 draw additional 5-step rollouts from PPO v3's learned stochastic
        policy distribution (deterministic=False, fixed torch seed) and keep the
        best-so-far configuration at every checkpoint.
        """
        cache_key = (
            "ppo_v3_budget",
            layout_seed,
            ue_density_pct,
            tuple(cell_states),
            tuple(bool(x) for x in control_mask),
            float(partial_drop_db),
            agent_seed,
        )
        cached = self._search_cache.get(cache_key)
        if cached is not None:
            return cached

        best_kpi, trace, best_step, _ = self._run_ppo_v3_rollout(
            agent_seed, bank, control_mask, cell_states, partial_drop_db, selected_step=None
        )
        best_sc = _score(best_kpi)
        snapshots: dict[int, dict[str, Any]] = {6: best_kpi}

        max_budget = max(PPO_BUDGETS)
        checkpoint_set = set(PPO_BUDGETS)
        model = self._get_model("ppo_v3", agent_seed)
        phys_failed = np.array([s == "failed" for s in cell_states], dtype=bool)
        env = SonCompensationEnvV3([bank], max_steps=5, reward="b")

        # Seed torch deterministically for reproducible stochastic rollouts
        torch.manual_seed(int(layout_seed) * 1000 + int(agent_seed))
        evals_done = 6
        while evals_done < max_budget:
            obs, _ = env.reset(
                options={
                    "bank_idx": 0,
                    "failed_mask": control_mask,
                    "physical_failed_mask": phys_failed,
                }
            )
            for _ in range(env.max_steps):
                if evals_done >= max_budget:
                    break
                action, _ = model.predict(obs, deterministic=False)
                obs, _, _, _, _ = env.step(action)
                step_kpi = _eval_with_faults(bank, env.tilts, env.powers, cell_states, partial_drop_db)
                evals_done += 1
                sc = _score(step_kpi)
                if sc < best_sc:
                    best_sc = sc
                    best_kpi = step_kpi
                if evals_done in checkpoint_set:
                    snapshots[evals_done] = best_kpi

        result = (snapshots, trace, best_step)
        self._search_cache.set(cache_key, result)
        return result

    def _run_sa_from_warmstart(
        self,
        bank: dict[float, np.ndarray],
        control_mask: np.ndarray,
        cell_states: list[str],
        partial_drop_db: float,
        init_kpi: dict[str, Any],
        extra_budget: int,
        seed: int,
        extra_checkpoints: set[int] | None = None,
    ) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
        """Run simulated annealing from ``init_kpi`` for ``extra_budget`` evaluations."""
        healthy = np.where(~control_mask)[0]
        cur_tilts = np.asarray(init_kpi["tilts"], dtype=np.float32).copy()
        cur_powers = _apply_physical_faults(init_kpi["powers"], cell_states, partial_drop_db)
        cur_kpi = compute_kpis(mix_gain_bank(bank, cur_tilts), cur_tilts, cur_powers)
        best_kpi = cur_kpi
        best_sc = _score(cur_kpi)
        snaps: dict[int, dict[str, Any]] = {}
        if len(healthy) == 0:
            for c in extra_checkpoints or ():
                snaps[6 + c] = best_kpi
            return best_kpi, snaps

        rng = np.random.default_rng(seed)
        t0, t_end = 1.0, 0.01
        for step in range(2, extra_budget + 1):
            temp = t0 * (t_end / t0) ** ((step - 1) / max(extra_budget - 1, 1))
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
            if extra_checkpoints and step in extra_checkpoints:
                snaps[6 + step] = best_kpi
        return best_kpi, snaps

    def _run_hybrid_checkpoints(
        self,
        layout_seed: int,
        agent_seed: int,
        bank: dict[float, np.ndarray],
        control_mask: np.ndarray,
        cell_states: list[str],
        partial_drop_db: float,
        ue_density_pct: int,
    ) -> dict[int, dict[str, Any]]:
        """Run PPO v3 + SA up to 1,030 total evals, caching every slider stop.

        Budgets 6..206 preserve the exact frozen Phase R 200-step SA cooling schedule;
        budgets 506 (6+500) and 1030 (6+1024) run with their matching cooling horizons.
        """
        cache_key = (
            "hybrid_v2",
            layout_seed,
            ue_density_pct,
            tuple(cell_states),
            tuple(bool(x) for x in control_mask),
            float(partial_drop_db),
            agent_seed,
        )
        cached = self._search_cache.get(cache_key)
        if cached is not None:
            return cached

        best_ppo_kpi, _, _, _ = self._run_ppo_v3_rollout(
            agent_seed, bank, control_mask, cell_states, partial_drop_db, selected_step=None
        )
        snapshots: dict[int, dict[str, Any]] = {6: best_ppo_kpi}

        # Exact frozen Phase R 200-step horizon for 26, 51, 96, 206
        _, base_snaps = self._run_sa_from_warmstart(
            bank,
            control_mask,
            cell_states,
            partial_drop_db,
            best_ppo_kpi,
            extra_budget=max(HYBRID_BASE_EXTRA_BUDGETS),
            seed=layout_seed + int(agent_seed),
            extra_checkpoints=set(HYBRID_BASE_EXTRA_BUDGETS),
        )
        snapshots.update(base_snaps)

        # Extended horizons: 506 (6+500) and 1030 (6+1024) with dedicated cooling schedules
        for total_b, extra_b in HYBRID_EXTENDED_EXTRA.items():
            ext_best, _ = self._run_sa_from_warmstart(
                bank,
                control_mask,
                cell_states,
                partial_drop_db,
                best_ppo_kpi,
                extra_budget=extra_b,
                seed=layout_seed + int(agent_seed),
            )
            snapshots[total_b] = ext_best

        self._search_cache.set(cache_key, snapshots)
        return snapshots

    def _run_random_search_checkpoints(
        self,
        layout_seed: int,
        bank: dict[float, np.ndarray],
        control_mask: np.ndarray,
        cell_states: list[str],
        partial_drop_db: float,
        ue_density_pct: int,
        budget: int = CLASSICAL_BUDGET,
    ) -> dict[int, dict[str, Any]]:
        """Run random search once and record best-so-far KPIs at classical budget checkpoints."""
        cache_key = (
            "random_search_curve",
            layout_seed,
            ue_density_pct,
            tuple(cell_states),
            tuple(bool(x) for x in control_mask),
            float(partial_drop_db),
            budget,
        )
        cached = self._search_cache.get(cache_key)
        if cached is not None:
            return cached

        rng = np.random.default_rng(layout_seed)
        tilt_arr = np.asarray(TILT_LEVELS, dtype=np.float32)
        cp_set = {cp for cp in CLASSICAL_CURVE_CHECKPOINTS if cp <= budget}
        cp_set.add(budget)
        snapshots: dict[int, dict[str, Any]] = {}
        best_kpi: dict[str, Any] | None = None
        best_sc = (float("inf"), float("inf"))
        for step in range(1, budget + 1):
            tilts = tilt_arr[rng.integers(0, len(tilt_arr), size=NUM_CELLS)]
            powers = rng.uniform(POWER_MIN_DBM, POWER_MAX_DBM, size=NUM_CELLS).astype(np.float32)
            powers = _apply_physical_faults(powers, cell_states, partial_drop_db)
            kpi = compute_kpis(mix_gain_bank(bank, tilts), tilts, powers)
            sc = _score(kpi)
            if sc < best_sc:
                best_sc = sc
                best_kpi = kpi
            if step in cp_set:
                assert best_kpi is not None
                snapshots[step] = best_kpi
        assert best_kpi is not None
        self._search_cache.set(cache_key, snapshots)
        return snapshots

    def _run_random_search(
        self,
        layout_seed: int,
        bank: dict[float, np.ndarray],
        control_mask: np.ndarray,
        cell_states: list[str],
        partial_drop_db: float,
        ue_density_pct: int,
        budget: int = CLASSICAL_BUDGET,
    ) -> tuple[dict[str, Any], int]:
        if budget == CLASSICAL_BUDGET:
            snaps = self._run_random_search_checkpoints(
                layout_seed,
                bank,
                control_mask,
                cell_states,
                partial_drop_db,
                ue_density_pct,
                budget=budget,
            )
            return snaps[budget], budget

        cache_key = (
            "random_search",
            layout_seed,
            ue_density_pct,
            tuple(cell_states),
            tuple(bool(x) for x in control_mask),
            float(partial_drop_db),
            budget,
        )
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

    def _run_simulated_annealing_checkpoints(
        self,
        layout_seed: int,
        bank: dict[float, np.ndarray],
        control_mask: np.ndarray,
        cell_states: list[str],
        partial_drop_db: float,
        ue_density_pct: int,
        budget: int = CLASSICAL_BUDGET,
    ) -> tuple[dict[int, dict[str, Any]], int]:
        """Run simulated annealing once and record best-so-far KPIs at classical budget checkpoints."""
        cache_key = (
            "simulated_annealing_curve",
            layout_seed,
            ue_density_pct,
            tuple(cell_states),
            tuple(bool(x) for x in control_mask),
            float(partial_drop_db),
            budget,
        )
        cached = self._search_cache.get(cache_key)
        if cached is not None:
            return cached

        healthy = np.where(~control_mask)[0]
        cur_tilts = np.full(NUM_CELLS, DEFAULT_TILT_DEG, dtype=np.float32)
        cur_powers = _apply_physical_faults(
            np.full(NUM_CELLS, DEFAULT_POWER_DBM, dtype=np.float32),
            cell_states,
            partial_drop_db,
        )
        cur_kpi = compute_kpis(mix_gain_bank(bank, cur_tilts), cur_tilts, cur_powers)
        cp_list = [cp for cp in CLASSICAL_CURVE_CHECKPOINTS if cp <= budget]
        if budget not in cp_list:
            cp_list.append(budget)
        if len(healthy) == 0:
            snapshots = {cp: cur_kpi for cp in cp_list}
            res = (snapshots, 1)
            self._search_cache.set(cache_key, res)
            return res

        cp_set = set(cp_list)
        snapshots = {}
        best_kpi = cur_kpi
        best_sc = _score(cur_kpi)
        if 1 in cp_set:
            snapshots[1] = best_kpi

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
            if step in cp_set:
                snapshots[step] = best_kpi

        res = (snapshots, budget)
        self._search_cache.set(cache_key, res)
        return res

    def _run_simulated_annealing(
        self,
        layout_seed: int,
        bank: dict[float, np.ndarray],
        control_mask: np.ndarray,
        cell_states: list[str],
        partial_drop_db: float,
        ue_density_pct: int,
        budget: int = CLASSICAL_BUDGET,
    ) -> tuple[dict[str, Any], int]:
        if budget == CLASSICAL_BUDGET:
            snaps, n_evals = self._run_simulated_annealing_checkpoints(
                layout_seed,
                bank,
                control_mask,
                cell_states,
                partial_drop_db,
                ue_density_pct,
                budget=budget,
            )
            return snaps[budget], n_evals

        cache_key = (
            "simulated_annealing",
            layout_seed,
            ue_density_pct,
            tuple(cell_states),
            tuple(bool(x) for x in control_mask),
            float(partial_drop_db),
            budget,
        )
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
        ppo_budget: int = 6,
        hybrid_budget: int = 206,
        partial_drop_db: float = 20.0,
        manual_tilts: list[float] | None = None,
        manual_powers: list[float] | None = None,
        mask_source: MaskSource = "oracle",
        noise_db: float = 1.5,
        ue_density_pct: int = 100,
        noise_seed: int = 31415,
        include_detector: bool = True,
        ppo_step: int | None = None,
    ) -> dict[str, Any]:
        if len(cell_states) != NUM_CELLS:
            raise ValueError(f"Expected {NUM_CELLS} cell states, got {len(cell_states)}")
        for st in cell_states:
            if st not in ("healthy", "failed", "partial"):
                raise ValueError(f"Invalid cell state: {st!r}")

        full_bank, full_ue_xy = self._get_bank(layout_seed)
        bank, ue_xy, ue_indices = _subset_gain_bank(full_bank, full_ue_xy, layout_seed, ue_density_pct)
        true_control_mask = np.array([s != "healthy" for s in cell_states], dtype=bool)
        has_fault = bool(np.any(true_control_mask))

        # Reference 1: Healthy network (all 9 cells at default 10° / 40 dBm)
        default_tilts = np.full(NUM_CELLS, DEFAULT_TILT_DEG, dtype=np.float32)
        default_powers = np.full(NUM_CELLS, DEFAULT_POWER_DBM, dtype=np.float32)
        kpi_healthy = compute_kpis(mix_gain_bank(bank, default_tilts), default_tilts, default_powers)

        # Reference 2: Current fault state with No Action (before compensation)
        kpi_before = _eval_with_faults(bank, default_tilts, default_powers, cell_states, partial_drop_db)

        # Optional Detector v3 closed-loop prediction
        detector_diag: dict[str, Any] | None = None
        active_control_mask = true_control_mask
        if (include_detector or mask_source == "detector_v3") and DETECTOR_V3_PATH.exists():
            # Detector v3 baseline uses full-layout healthy KPI (matches closed_loop_v3.py)
            kpi_healthy_full = compute_kpis(
                mix_gain_bank(full_bank, default_tilts), default_tilts, default_powers
            )
            detector_diag, det_ctrl_mask = self._run_detector_v3(
                kpi_healthy_full, kpi_before, cell_states, noise_db=noise_db, noise_seed=noise_seed
            )
            if mask_source == "detector_v3":
                active_control_mask = det_ctrl_mask

        # Execute selected controller (WORKS EVEN WHEN NETWORK IS HEALTHY!)
        t0 = time.perf_counter()
        ppo_trace: list[dict[str, Any]] | None = None
        ppo_best_step: int | None = None
        ppo_curve: list[dict[str, Any]] | None = None
        hybrid_curve: list[dict[str, Any]] | None = None
        n_evals = 1

        if model_id == "no_action":
            kpi_after = kpi_before
            n_evals = 1
        elif model_id == "manual":
            t_arr = (
                np.asarray(manual_tilts, dtype=np.float32)
                if manual_tilts is not None
                else default_tilts.copy()
            )
            p_arr = (
                np.asarray(manual_powers, dtype=np.float32)
                if manual_powers is not None
                else default_powers.copy()
            )
            if len(t_arr) != NUM_CELLS or len(p_arr) != NUM_CELLS:
                raise ValueError("manual_tilts and manual_powers must have length 9")
            # Snap manual tilts to nearest supported gain-bank tilt level
            valid_tilts = np.asarray(TILT_LEVELS, dtype=np.float32)
            snapped = np.array(
                [float(valid_tilts[np.argmin(np.abs(valid_tilts - v))]) for v in t_arr],
                dtype=np.float32,
            )
            clipped_p = np.clip(p_arr, POWER_MIN_DBM, POWER_MAX_DBM)
            kpi_after = _eval_with_faults(bank, snapped, clipped_p, cell_states, partial_drop_db)
            n_evals = 1
        elif model_id == "max_power":
            max_p = np.full(NUM_CELLS, POWER_MAX_DBM, dtype=np.float32)
            kpi_after = _eval_with_faults(bank, default_tilts, max_p, cell_states, partial_drop_db)
            n_evals = 1
        elif model_id == "greedy_tilt":
            kpi_after, n_evals = self._run_greedy_tilt(
                bank, active_control_mask, cell_states, partial_drop_db
            )
        elif model_id == "ppo_v1":
            kpi_after, n_evals = self._run_ppo_v1(
                bank, active_control_mask, cell_states, partial_drop_db
            )
        elif model_id in ("ppo_v2", "sac_v3"):
            kpi_after, n_evals = self._run_v2_or_sac(
                model_id, agent_seed, bank, active_control_mask, cell_states, partial_drop_db
            )
        elif model_id == "ppo_v3":
            if ppo_budget not in PPO_BUDGETS:
                ppo_budget = min(PPO_BUDGETS, key=lambda b: abs(b - ppo_budget))
            if ppo_budget == 6 and ppo_step is not None:
                kpi_after, ppo_trace, ppo_best_step, n_evals = self._run_ppo_v3_rollout(
                    agent_seed,
                    bank,
                    active_control_mask,
                    cell_states,
                    partial_drop_db,
                    selected_step=ppo_step,
                )
            else:
                snaps, ppo_trace, ppo_best_step = self._run_ppo_v3_budget_checkpoints(
                    layout_seed,
                    agent_seed,
                    bank,
                    active_control_mask,
                    cell_states,
                    partial_drop_db,
                    ue_density_pct=ue_density_pct,
                )
                kpi_after = snaps[ppo_budget]
                n_evals = int(ppo_budget)
                ppo_curve = [
                    {
                        "budget": int(b),
                        "qos_outage_pct": round(float(snaps[b]["qos_outage_pct"]), 2),
                        "mean_sinr_db": round(float(snaps[b]["mean_sinr_db"]), 2),
                        "throughput_mbps": round(float(snaps[b]["throughput_mbps"]), 2),
                    }
                    for b in PPO_BUDGETS
                ]
        elif model_id == "hybrid":
            if hybrid_budget not in HYBRID_BUDGETS:
                hybrid_budget = min(HYBRID_BUDGETS, key=lambda b: abs(b - hybrid_budget))
            snaps = self._run_hybrid_checkpoints(
                layout_seed,
                agent_seed,
                bank,
                active_control_mask,
                cell_states,
                partial_drop_db,
                ue_density_pct=ue_density_pct,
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
                layout_seed,
                bank,
                active_control_mask,
                cell_states,
                partial_drop_db,
                ue_density_pct=ue_density_pct,
            )
        elif model_id == "simulated_annealing":
            kpi_after, n_evals = self._run_simulated_annealing(
                layout_seed,
                bank,
                active_control_mask,
                cell_states,
                partial_drop_db,
                ue_density_pct=ue_density_pct,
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
                    "id": int(ue_indices[i]),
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
                    "controlled_as_fault": bool(active_control_mask[j]),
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
            "ue_density_pct": int(ue_density_pct),
            "model_id": model_id,
            "agent_seed": int(agent_seed),
            "ppo_budget": int(ppo_budget) if model_id == "ppo_v3" else None,
            "hybrid_budget": int(hybrid_budget) if model_id == "hybrid" else None,
            "ppo_step": ppo_step if (model_id == "ppo_v3" and ppo_budget == 6) else None,
            "ppo_best_step": ppo_best_step,
            "mask_source": mask_source,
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
            "detector": detector_diag,
            "ppo_trace": ppo_trace,
            "ppo_curve": ppo_curve,
            "hybrid_curve": hybrid_curve,
        }

    # ------------------------------------------------------------------
    # Frozen Benchmark Explorer (read-only over results/tables/*.csv)
    # ------------------------------------------------------------------
    def get_benchmarks(self) -> dict[str, Any]:
        with self._lock:
            if self._benchmarks_cache is not None:
                return self._benchmarks_cache

        payload: dict[str, Any] = {}

        # 1. Final test comparison (layouts 201-203)
        comp_path = TABLES_DIR / "final_comparison.csv"
        if comp_path.exists():
            df = pd.read_csv(comp_path)
            payload["comparison"] = df.to_dict(orient="records")
        else:
            payload["comparison"] = []

        # 2. Paired bootstrap CIs
        boot_path = TABLES_DIR / "final_bootstrap.csv"
        if boot_path.exists():
            df = pd.read_csv(boot_path)
            payload["bootstrap"] = df.to_dict(orient="records")
        else:
            payload["bootstrap"] = []

        # 3. Budget curve (classical + PPO + hybrid aggregated by outage_type, method, budget)
        budget_series: list[dict[str, Any]] = []
        bud_path = TABLES_DIR / "final_budget.csv"
        if bud_path.exists():
            dfb = pd.read_csv(bud_path)
            agg = (
                dfb.groupby(["outage_type", "method", "budget"], as_index=False)["qos_outage_pct"]
                .mean()
                .sort_values(["outage_type", "method", "budget"])
            )
            for _, row in agg.iterrows():
                budget_series.append(
                    {
                        "outage_type": str(row["outage_type"]),
                        "method": str(row["method"]),
                        "budget": int(row["budget"]),
                        "qos_outage_pct": round(float(row["qos_outage_pct"]), 3),
                    }
                )
        hyb_path = TABLES_DIR / "final_hybrid.csv"
        if hyb_path.exists():
            dfh = pd.read_csv(hyb_path)
            agg_h = (
                dfh.groupby(["outage_type", "method", "budget"], as_index=False)["qos_outage_pct"]
                .mean()
                .sort_values(["outage_type", "method", "budget"])
            )
            for _, row in agg_h.iterrows():
                budget_series.append(
                    {
                        "outage_type": str(row["outage_type"]),
                        "method": str(row["method"]),
                        "budget": int(row["budget"]),
                        "qos_outage_pct": round(float(row["qos_outage_pct"]), 3),
                    }
                )
        payload["budget_curve"] = budget_series

        # 4. Closed-loop summary (test)
        cl_path = TABLES_DIR / "final_closed_loop.csv"
        if cl_path.exists():
            dfc = pd.read_csv(cl_path)
            cl_rows = []
            for otype, grp in dfc.groupby("outage_type"):
                cl_rows.append(
                    {
                        "outage_type": str(otype),
                        "oracle_qos_mean": round(float(grp["qos_oracle_pct"].mean()), 2),
                        "oracle_qos_std": round(float(grp.groupby("agent_seed")["qos_oracle_pct"].mean().std(ddof=1)), 2),
                        "detected_qos_mean": round(float(grp["qos_detected_pct"].mean()), 2),
                        "detected_qos_std": round(float(grp.groupby("agent_seed")["qos_detected_pct"].mean().std(ddof=1)), 2),
                        "qos_gap_pct": round(float(grp["qos_gap_pct"].mean()), 2),
                        "mask_exact_pct": round(float(grp["mask_exact"].mean()) * 100.0, 2),
                        "control_exact_pct": round(float(grp["control_mask_exact"].mean()) * 100.0, 2),
                    }
                )
            payload["closed_loop"] = cl_rows
        else:
            payload["closed_loop"] = []

        # 5. Stress tests (test)
        stress_path = TABLES_DIR / "final_stress.csv"
        if stress_path.exists():
            dfs = pd.read_csv(stress_path)
            payload["stress"] = dfs.to_dict(orient="records")
        else:
            payload["stress"] = []

        # 6. Detector v3 validation classification report
        det_path = TABLES_DIR / "detector_v3_val.csv"
        if det_path.exists():
            dfd = pd.read_csv(det_path)
            payload["detector_val"] = dfd.to_dict(orient="records")
        else:
            payload["detector_val"] = []

        # 7. Ablation study (validation)
        abl_path = TABLES_DIR / "ablation_val.csv"
        if abl_path.exists():
            dfa = pd.read_csv(abl_path)
            payload["ablation"] = dfa[dfa["method"] == "best5"].to_dict(orient="records")
        else:
            payload["ablation"] = []

        # 8. Official figure list
        figs = sorted(p.name for p in FIGURES_DIR.glob("*.png")) if FIGURES_DIR.exists() else []
        payload["figures"] = figs

        with self._lock:
            self._benchmarks_cache = payload
        return payload

    # ------------------------------------------------------------------
    # Live Dynamic Benchmarks (runs all controllers in real time, cached)
    # ------------------------------------------------------------------
    def _resolve_benchmark_scenarios(
        self,
        scenario_mode: ScenarioMode,
        custom_cell_states: list[str] | None,
    ) -> tuple[str, list[list[str]]]:
        if scenario_mode == "custom":
            states = list(custom_cell_states) if custom_cell_states else ["healthy"] * NUM_CELLS
            if len(states) != NUM_CELLS:
                raise ValueError(f"Expected {NUM_CELLS} cell states, got {len(states)}")
            faults = [CELL_NAMES[i] for i, s in enumerate(states) if s != "healthy"]
            label = (
                "Custom: Healthy Baseline"
                if not faults
                else f"Custom: {', '.join(f.replace('Site', 'S').replace('_Sec', '·C') for f in faults[:3])}"
                + (f" (+{len(faults) - 3})" if len(faults) > 3 else "")
            )
            return label, [states]

        if scenario_mode == "healthy":
            return "Healthy Network (All 9 Cells OK)", [["healthy"] * NUM_CELLS]

        if scenario_mode == "single_cell":
            arr = ["healthy"] * NUM_CELLS
            arr[1] = "failed"
            return "Single-Cell Outage (Site0_Sec1)", [arr]

        if scenario_mode == "full_site":
            arr = ["healthy"] * NUM_CELLS
            arr[3] = arr[4] = arr[5] = "failed"
            return "Full-Site Outage (Site1)", [arr]

        if scenario_mode == "double_cell":
            arr = ["healthy"] * NUM_CELLS
            arr[1] = arr[7] = "failed"
            return "Double-Cell Outage (Site0_Sec1 + Site2_Sec1)", [arr]

        if scenario_mode == "partial":
            arr = ["healthy"] * NUM_CELLS
            arr[1] = "partial"
            return "Partial Degradation (Site0_Sec1 −20 dB)", [arr]

        if scenario_mode == "all_sites":
            scens: list[list[str]] = []
            for s_idx in range(len(SITES)):
                arr = ["healthy"] * NUM_CELLS
                for sec in range(SECTORS_PER_SITE):
                    arr[s_idx * SECTORS_PER_SITE + sec] = "failed"
                scens.append(arr)
            return "All 3 Full-Site Outages (Mean)", scens

        if scenario_mode == "all_cells":
            scens = []
            for c_idx in range(NUM_CELLS):
                arr = ["healthy"] * NUM_CELLS
                arr[c_idx] = "failed"
                scens.append(arr)
            return "All 9 Single-Cell Outages (Mean)", scens

        raise ValueError(f"Unsupported scenario_mode: {scenario_mode!r}")

    def _agg_kpi_list(self, kpis: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "qos_outage_pct": round(float(np.mean([k["qos_outage_pct"] for k in kpis])), 2),
            "rlf_pct": round(float(np.mean([k["rlf_pct"] for k in kpis])), 2),
            "mean_sinr_db": round(float(np.mean([k["mean_sinr_db"] for k in kpis])), 2),
            "p05_sinr_db": round(float(np.mean([k["p05_sinr_db"] for k in kpis])), 2),
            "throughput_mbps": round(float(np.mean([k["throughput_mbps"] for k in kpis])), 2),
            "cell_qos_ratios": [
                round(float(v) * 100.0, 2)
                for v in np.mean([k["cell_qos_ratios"] for k in kpis], axis=0)
            ],
            "cell_mean_sinr_db": [
                round(float(v), 2)
                for v in np.mean([k["cell_mean_sinr_db"] for k in kpis], axis=0)
            ],
            "cell_loads": [
                round(float(v), 1)
                for v in np.mean([k["cell_loads"] for k in kpis], axis=0)
            ],
        }

    def run_live_benchmarks(
        self,
        layout_seed: int = 201,
        scenario_mode: ScenarioMode = "custom",
        cell_states: list[str] | None = None,
        agent_seed: int = 42,
        ppo_budget: int = 200,
        hybrid_budget: int = 1030,
        mask_source: MaskSource = "oracle",
        noise_db: float = 1.5,
        ue_density_pct: int = 100,
        noise_seed: int = 31415,
        partial_drop_db: float = 20.0,
    ) -> dict[str, Any]:
        if ppo_budget not in PPO_BUDGETS:
            ppo_budget = min(PPO_BUDGETS, key=lambda b: abs(b - ppo_budget))
        if hybrid_budget not in HYBRID_BUDGETS:
            hybrid_budget = min(HYBRID_BUDGETS, key=lambda b: abs(b - hybrid_budget))

        scenario_label, scenario_list = self._resolve_benchmark_scenarios(scenario_mode, cell_states)
        cache_key = (
            "live_bench_v2",
            int(layout_seed),
            scenario_mode,
            tuple(scenario_list[0]) if scenario_mode == "custom" else None,
            int(agent_seed),
            mask_source,
            float(noise_db),
            int(ue_density_pct),
            int(noise_seed),
            float(partial_drop_db),
        )

        t_start = time.perf_counter()
        cached_core = self._search_cache.get(cache_key)

        if cached_core is None:
            full_bank, full_ue_xy = self._get_bank(layout_seed)
            bank, _, _ = _subset_gain_bank(full_bank, full_ue_xy, layout_seed, ue_density_pct)
            default_tilts = np.full(NUM_CELLS, DEFAULT_TILT_DEG, dtype=np.float32)
            default_powers = np.full(NUM_CELLS, DEFAULT_POWER_DBM, dtype=np.float32)

            kpi_healthy = compute_kpis(mix_gain_bank(bank, default_tilts), default_tilts, default_powers)
            kpi_healthy_full = compute_kpis(
                mix_gain_bank(full_bank, default_tilts), default_tilts, default_powers
            )

            buckets: dict[str, list[dict[str, Any]]] = {
                "no_action": [],
                "max_power": [],
                "greedy_tilt": [],
                "ppo_v1": [],
                "ppo_v2": [],
                "sac_v3": [],
                "random_search": [],
                "simulated_annealing": [],
            }
            ppo_curve_buckets: dict[int, list[dict[str, Any]]] = {b: [] for b in PPO_BUDGETS}
            hybrid_curve_buckets: dict[int, list[dict[str, Any]]] = {b: [] for b in HYBRID_BUDGETS}
            random_curve_buckets: dict[int, list[dict[str, Any]]] = {b: [] for b in CLASSICAL_CURVE_CHECKPOINTS}
            sa_curve_buckets: dict[int, list[dict[str, Any]]] = {b: [] for b in CLASSICAL_CURVE_CHECKPOINTS}
            eval_counts: dict[str, list[int]] = {k: [] for k in buckets}
            timings_ms: dict[str, list[float]] = {k: [] for k in buckets}
            ppo_timings_ms: dict[int, list[float]] = {b: [] for b in PPO_BUDGETS}
            hybrid_timings_ms: dict[int, list[float]] = {b: [] for b in HYBRID_BUDGETS}
            rs_timings_ms: dict[int, list[float]] = {b: [] for b in CLASSICAL_CURVE_CHECKPOINTS}
            sa_timings_ms: dict[int, list[float]] = {b: [] for b in CLASSICAL_CURVE_CHECKPOINTS}

            for sc_idx, sc_states in enumerate(scenario_list):
                true_ctrl = np.array([s != "healthy" for s in sc_states], dtype=bool)
                k_bef = _eval_with_faults(bank, default_tilts, default_powers, sc_states, partial_drop_db)
                ctrl_mask = true_ctrl
                if mask_source == "detector_v3" and DETECTOR_V3_PATH.exists():
                    _, det_mask = self._run_detector_v3(
                        kpi_healthy_full,
                        k_bef,
                        sc_states,
                        noise_db=noise_db,
                        noise_seed=noise_seed + sc_idx,
                    )
                    ctrl_mask = det_mask

                # 1. No Action
                buckets["no_action"].append(k_bef)
                eval_counts["no_action"].append(1)
                timings_ms["no_action"].append(0.2)

                # 2. Max Power
                t0 = time.perf_counter()
                k_mp = _eval_with_faults(
                    bank,
                    default_tilts,
                    np.full(NUM_CELLS, POWER_MAX_DBM, dtype=np.float32),
                    sc_states,
                    partial_drop_db,
                )
                timings_ms["max_power"].append((time.perf_counter() - t0) * 1000.0)
                buckets["max_power"].append(k_mp)
                eval_counts["max_power"].append(1)

                # 3. Greedy Tilt
                t0 = time.perf_counter()
                k_gt, n_gt = self._run_greedy_tilt(bank, ctrl_mask, sc_states, partial_drop_db)
                timings_ms["greedy_tilt"].append((time.perf_counter() - t0) * 1000.0)
                buckets["greedy_tilt"].append(k_gt)
                eval_counts["greedy_tilt"].append(n_gt)

                # 4. PPO v1
                if V1_PPO_PATH.exists():
                    t0 = time.perf_counter()
                    k_v1, n_v1 = self._run_ppo_v1(bank, ctrl_mask, sc_states, partial_drop_db)
                    timings_ms["ppo_v1"].append((time.perf_counter() - t0) * 1000.0)
                    buckets["ppo_v1"].append(k_v1)
                    eval_counts["ppo_v1"].append(n_v1)

                # 5. PPO v2
                if (MODELS_DIR / f"ppo_v2_seed{agent_seed}.zip").exists():
                    t0 = time.perf_counter()
                    k_v2, n_v2 = self._run_v2_or_sac(
                        "ppo_v2", agent_seed, bank, ctrl_mask, sc_states, partial_drop_db
                    )
                    timings_ms["ppo_v2"].append((time.perf_counter() - t0) * 1000.0)
                    buckets["ppo_v2"].append(k_v2)
                    eval_counts["ppo_v2"].append(n_v2)

                # 6. SAC v3
                if (MODELS_DIR / f"sac_v3_seed{agent_seed}.zip").exists():
                    t0 = time.perf_counter()
                    k_sac, n_sac = self._run_v2_or_sac(
                        "sac_v3", agent_seed, bank, ctrl_mask, sc_states, partial_drop_db
                    )
                    timings_ms["sac_v3"].append((time.perf_counter() - t0) * 1000.0)
                    buckets["sac_v3"].append(k_sac)
                    eval_counts["sac_v3"].append(n_sac)

                # 7. PPO v3 across all budgets (6..200)
                if (MODELS_DIR / f"ppo_v3_seed{agent_seed}.zip").exists():
                    t0 = time.perf_counter()
                    ppo_snaps, _, _ = self._run_ppo_v3_budget_checkpoints(
                        layout_seed,
                        agent_seed,
                        bank,
                        ctrl_mask,
                        sc_states,
                        partial_drop_db,
                        ue_density_pct=ue_density_pct,
                    )
                    elapsed = (time.perf_counter() - t0) * 1000.0
                    for b in PPO_BUDGETS:
                        ppo_curve_buckets[b].append(ppo_snaps[b])
                        ppo_timings_ms[b].append(elapsed * (b / max(PPO_BUDGETS)))

                    # 8. Hybrid PPO v3 + SA across all budgets (6..1030)
                    t0 = time.perf_counter()
                    hyb_snaps = self._run_hybrid_checkpoints(
                        layout_seed,
                        agent_seed,
                        bank,
                        ctrl_mask,
                        sc_states,
                        partial_drop_db,
                        ue_density_pct=ue_density_pct,
                    )
                    elapsed_h = (time.perf_counter() - t0) * 1000.0
                    for b in HYBRID_BUDGETS:
                        hybrid_curve_buckets[b].append(hyb_snaps[b])
                        hybrid_timings_ms[b].append(elapsed_h * (b / max(HYBRID_BUDGETS)))

                # 9. Random Search (1..2,000 curve)
                t0 = time.perf_counter()
                rs_snaps = self._run_random_search_checkpoints(
                    layout_seed,
                    bank,
                    ctrl_mask,
                    sc_states,
                    partial_drop_db,
                    ue_density_pct=ue_density_pct,
                )
                elapsed_rs = (time.perf_counter() - t0) * 1000.0
                timings_ms["random_search"].append(elapsed_rs)
                buckets["random_search"].append(rs_snaps[CLASSICAL_BUDGET])
                eval_counts["random_search"].append(CLASSICAL_BUDGET)
                for b in CLASSICAL_CURVE_CHECKPOINTS:
                    random_curve_buckets[b].append(rs_snaps[b])
                    rs_timings_ms[b].append(elapsed_rs * (b / CLASSICAL_BUDGET))

                # 10. Simulated Annealing (1..2,000 curve)
                t0 = time.perf_counter()
                sa_snaps, n_sa = self._run_simulated_annealing_checkpoints(
                    layout_seed,
                    bank,
                    ctrl_mask,
                    sc_states,
                    partial_drop_db,
                    ue_density_pct=ue_density_pct,
                )
                elapsed_sa = (time.perf_counter() - t0) * 1000.0
                timings_ms["simulated_annealing"].append(elapsed_sa)
                buckets["simulated_annealing"].append(sa_snaps[CLASSICAL_BUDGET])
                eval_counts["simulated_annealing"].append(n_sa)
                for b in CLASSICAL_CURVE_CHECKPOINTS:
                    sa_curve_buckets[b].append(sa_snaps[b])
                    sa_timings_ms[b].append(elapsed_sa * (b / CLASSICAL_BUDGET))

            cached_core = {
                "healthy_ref": self._agg_kpi_list([kpi_healthy]),
                "base_methods": {
                    k: {
                        **self._agg_kpi_list(v),
                        "n_evaluations": int(round(float(np.mean(eval_counts[k])))),
                        "compute_ms": round(float(np.mean(timings_ms[k])), 2),
                    }
                    for k, v in buckets.items()
                    if v
                },
                "ppo_curve_full": {
                    b: {
                        **self._agg_kpi_list(v),
                        "budget": int(b),
                        "n_evaluations": int(b),
                        "compute_ms": round(float(np.mean(ppo_timings_ms[b])), 2),
                    }
                    for b, v in ppo_curve_buckets.items()
                    if v
                },
                "hybrid_curve_full": {
                    b: {
                        **self._agg_kpi_list(v),
                        "budget": int(b),
                        "n_evaluations": int(b),
                        "compute_ms": round(float(np.mean(hybrid_timings_ms[b])), 2),
                    }
                    for b, v in hybrid_curve_buckets.items()
                    if v
                },
                "random_curve_full": {
                    b: {
                        **self._agg_kpi_list(v),
                        "budget": int(b),
                        "n_evaluations": int(b),
                        "compute_ms": round(float(np.mean(rs_timings_ms[b])), 2),
                    }
                    for b, v in random_curve_buckets.items()
                    if v
                },
                "sa_curve_full": {
                    b: {
                        **self._agg_kpi_list(v),
                        "budget": int(b),
                        "n_evaluations": int(b),
                        "compute_ms": round(float(np.mean(sa_timings_ms[b])), 2),
                    }
                    for b, v in sa_curve_buckets.items()
                    if v
                },
            }
            self._search_cache.set(cache_key, cached_core)

        no_action_ref = cached_core["base_methods"]["no_action"]
        healthy_ref = cached_core["healthy_ref"]
        no_act_qos = float(no_action_ref["qos_outage_pct"])

        def _make_row(
            row_id: str,
            model_id: str,
            label: str,
            group: str,
            raw: dict[str, Any],
            budget_param: int | None = None,
        ) -> dict[str, Any]:
            return {
                "id": row_id,
                "model_id": model_id,
                "label": label,
                "group": group,
                "budget_param": budget_param,
                "n_evaluations": int(raw["n_evaluations"]),
                "qos_outage_pct": float(raw["qos_outage_pct"]),
                "qos_gain_pp": round(no_act_qos - float(raw["qos_outage_pct"]), 2),
                "rlf_pct": float(raw["rlf_pct"]),
                "mean_sinr_db": float(raw["mean_sinr_db"]),
                "p05_sinr_db": float(raw["p05_sinr_db"]),
                "throughput_mbps": float(raw["throughput_mbps"]),
                "compute_ms": float(raw["compute_ms"]),
                "cell_qos_ratios": raw["cell_qos_ratios"],
                "cell_mean_sinr_db": raw["cell_mean_sinr_db"],
                "cell_loads": raw["cell_loads"],
            }

        methods: list[dict[str, Any]] = []
        base = cached_core["base_methods"]
        methods.append(_make_row("no_action", "no_action", "No Action", "Baselines", base["no_action"]))
        methods.append(_make_row("max_power", "max_power", "Max Power (48 dBm)", "Baselines", base["max_power"]))
        methods.append(_make_row("greedy_tilt", "greedy_tilt", "Greedy Tilt Search", "Baselines", base["greedy_tilt"]))
        if "ppo_v1" in base:
            methods.append(_make_row("ppo_v1", "ppo_v1", "PPO v1 (Legacy)", "RL Policies", base["ppo_v1"]))
        if "ppo_v2" in base:
            methods.append(_make_row("ppo_v2", "ppo_v2", "PPO v2 (Mask)", "RL Policies", base["ppo_v2"]))
        if "sac_v3" in base:
            methods.append(_make_row("sac_v3", "sac_v3", "SAC v3 (Off-Policy)", "RL Policies", base["sac_v3"]))

        ppo_full = cached_core["ppo_curve_full"]
        if 6 in ppo_full:
            methods.append(_make_row("ppo_v3_6", "ppo_v3", "PPO v3 (Best-of-5, 6)", "RL Policies", ppo_full[6], budget_param=6))
        if ppo_budget != 6 and ppo_budget in ppo_full:
            methods.append(
                _make_row(
                    f"ppo_v3_{ppo_budget}",
                    "ppo_v3",
                    f"PPO v3 ({ppo_budget} evals)",
                    "RL Policies",
                    ppo_full[ppo_budget],
                    budget_param=int(ppo_budget),
                )
            )

        hyb_full = cached_core["hybrid_curve_full"]
        if 206 in hyb_full:
            methods.append(_make_row("hybrid_206", "hybrid", "Hybrid PPO+SA (206)", "Hybrid RL + Search", hyb_full[206], budget_param=206))
        if hybrid_budget != 206 and hybrid_budget in hyb_full:
            methods.append(
                _make_row(
                    f"hybrid_{hybrid_budget}",
                    "hybrid",
                    f"Hybrid PPO+SA ({hybrid_budget})",
                    "Hybrid RL + Search",
                    hyb_full[hybrid_budget],
                    budget_param=int(hybrid_budget),
                )
            )

        methods.append(_make_row("random_search", "random_search", "Random Search (2,000)", "Classical Search", base["random_search"]))
        methods.append(_make_row("simulated_annealing", "simulated_annealing", "Sim. Annealing (2,000)", "Classical Search", base["simulated_annealing"]))

        # Build multi-stage recovery waterfall (Spec Pattern 8)
        waterfall = [
            {
                "stage": "Healthy Baseline",
                "sub": "All 9 cells @ 10° / 40 dBm",
                "qos": float(healthy_ref["qos_outage_pct"]),
                "delta": 0.0,
                "kind": "base",
            },
            {
                "stage": "Outage Impact (No Action)",
                "sub": scenario_label,
                "qos": no_act_qos,
                "delta": round(no_act_qos - float(healthy_ref["qos_outage_pct"]), 2),
                "kind": "loss",
            },
        ]
        prev_qos = no_act_qos
        if 6 in ppo_full:
            q6 = float(ppo_full[6]["qos_outage_pct"])
            waterfall.append({
                "stage": "PPO v3 (Best-of-5, 6 evals)",
                "sub": "Fast deterministic RL policy",
                "qos": q6,
                "delta": round(q6 - prev_qos, 2),
                "kind": "gain" if q6 <= prev_qos else "loss",
            })
            prev_qos = q6
        if ppo_budget != 6 and ppo_budget in ppo_full:
            qp = float(ppo_full[ppo_budget]["qos_outage_pct"])
            waterfall.append({
                "stage": f"PPO v3 Multi-Rollout ({ppo_budget} evals)",
                "sub": "Extra stochastic policy rollouts",
                "qos": qp,
                "delta": round(qp - prev_qos, 2),
                "kind": "gain" if qp <= prev_qos else "loss",
            })
            prev_qos = qp
        if hybrid_budget in hyb_full:
            qh = float(hyb_full[hybrid_budget]["qos_outage_pct"])
            ref_from = float(ppo_full[6]["qos_outage_pct"]) if 6 in ppo_full else no_act_qos
            waterfall.append({
                "stage": f"Hybrid PPO+SA ({hybrid_budget} evals)",
                "sub": "Simulated Annealing refinement from PPO-6",
                "qos": qh,
                "delta": round(qh - ref_from, 2),
                "kind": "gain" if qh <= ref_from else "loss",
            })
        qsa = float(base["simulated_annealing"]["qos_outage_pct"])
        waterfall.append({
            "stage": "Simulated Annealing (2,000 evals)",
            "sub": "High-budget classical search reference",
            "qos": qsa,
            "delta": round(qsa - no_act_qos, 2),
            "kind": "subtotal",
        })

        rs_full = cached_core["random_curve_full"]
        sa_full = cached_core["sa_curve_full"]
        total_ms = (time.perf_counter() - t_start) * 1000.0
        return {
            "layout_seed": int(layout_seed),
            "scenario_mode": scenario_mode,
            "scenario_label": scenario_label,
            "n_scenarios": len(scenario_list),
            "agent_seed": int(agent_seed),
            "ppo_budget": int(ppo_budget),
            "hybrid_budget": int(hybrid_budget),
            "mask_source": mask_source,
            "noise_db": float(noise_db),
            "ue_density_pct": int(ue_density_pct),
            "compute_ms": round(float(total_ms), 2),
            "healthy_ref": healthy_ref,
            "no_action_ref": no_action_ref,
            "methods": methods,
            "ppo_curve": [ppo_full[b] for b in PPO_BUDGETS if b in ppo_full],
            "hybrid_curve": [hyb_full[b] for b in HYBRID_BUDGETS if b in hyb_full],
            "random_curve": [rs_full[b] for b in CLASSICAL_CURVE_CHECKPOINTS if b in rs_full],
            "sa_curve": [sa_full[b] for b in CLASSICAL_CURVE_CHECKPOINTS if b in sa_full],
            "waterfall": waterfall,
        }
