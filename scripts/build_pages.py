"""Build the self-contained static GitHub Pages bundle in ``site/``.

Copies ``gui/frontend/`` assets, official PNG figures, and exports compact JSON
bundles for metadata, frozen benchmarks, gain banks, Detector v3 diagnostics,
and PyTorch RL/Hybrid policies across all canonical outage scenarios.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(1)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gui.backend.simulator import (  # noqa: E402
    DEFAULT_POWER_DBM,
    DEFAULT_TILT_DEG,
    DETECTOR_V3_PATH,
    HYBRID_BUDGETS,
    PPO_BUDGETS,
    SonGuiEngine,
    _eval_with_faults,
    _score,
)
from son.config import (  # noqa: E402
    FIGURES_DIR,
    GAIN_BANK_TEST_SEEDS,
    NUM_CELLS,
    TILT_LEVELS,
)
from son.envs_v3 import SonCompensationEnvV3  # noqa: E402
from son.kpi import compute_kpis, mix_gain_bank  # noqa: E402

FRONTEND_DIR = REPO_ROOT / "gui" / "frontend"
SITE_DIR = REPO_ROOT / "site"
STATIC_DATA_DIR = SITE_DIR / "static-data"
STATIC_FIGS_DIR = STATIC_DATA_DIR / "figures"


def _pack_tp(kpi: dict) -> list[list[float]]:
    tilts = [int(round(float(v))) for v in kpi["tilts"]]
    powers = [round(float(v), 2) for v in kpi["powers"]]
    return [tilts, powers]


def _canonical_scenarios() -> list[tuple[str, list[str]]]:
    scenarios: list[tuple[str, list[str]]] = [("healthy", ["healthy"] * NUM_CELLS)]
    for idx in range(NUM_CELLS):
        st = ["healthy"] * NUM_CELLS
        st[idx] = "failed"
        scenarios.append((f"sc_{idx}", st))
    for site_idx in range(3):
        st = ["healthy"] * NUM_CELLS
        st[site_idx * 3 : site_idx * 3 + 3] = ["failed", "failed", "failed"]
        scenarios.append((f"fs_{site_idx}", st))
    dbl = ["healthy"] * NUM_CELLS
    dbl[1] = "failed"
    dbl[7] = "failed"
    scenarios.append(("double_cell", dbl))
    part = ["healthy"] * NUM_CELLS
    part[1] = "partial"
    scenarios.append(("partial", part))
    return scenarios


def _extract_ppo_v3_trace_and_best(
    engine: SonGuiEngine,
    agent_seed: int,
    bank: dict[float, np.ndarray],
    ctrl_mask: np.ndarray,
    sc_states: list[str],
    partial_drop_db: float = 20.0,
) -> tuple[list[list[list[float]]], dict]:
    """Run one single 5-step PPO v3 deterministic rollout and return all 6 step pairs + best KPI."""
    model = engine._get_model("ppo_v3", agent_seed)
    phys_failed = np.array([s == "failed" for s in sc_states], dtype=bool)
    env = SonCompensationEnvV3([bank], max_steps=5, reward="b")
    obs, _ = env.reset(
        options={
            "bank_idx": 0,
            "failed_mask": ctrl_mask,
            "physical_failed_mask": phys_failed,
        }
    )
    init_kpi = _eval_with_faults(
        bank,
        np.full(NUM_CELLS, DEFAULT_TILT_DEG, dtype=np.float32),
        np.full(NUM_CELLS, DEFAULT_POWER_DBM, dtype=np.float32),
        sc_states,
        partial_drop_db,
    )
    trace_pairs = [_pack_tp(init_kpi)]
    best_kpi = init_kpi
    best_sc = _score(init_kpi)

    for _ in range(env.max_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, _, _, _ = env.step(action)
        sk = _eval_with_faults(bank, env.tilts, env.powers, sc_states, partial_drop_db)
        trace_pairs.append(_pack_tp(sk))
        sc = _score(sk)
        if sc < best_sc:
            best_sc = sc
            best_kpi = sk
    return trace_pairs, best_kpi


def main() -> None:
    if SITE_DIR.exists():
        shutil.rmtree(SITE_DIR)
    STATIC_FIGS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Copy frontend files & .nojekyll
    for fname in ("index.html", "styles.css", "app.js", "rf_engine.js"):
        shutil.copy2(FRONTEND_DIR / fname, SITE_DIR / fname)
    (SITE_DIR / ".nojekyll").write_text("", encoding="utf-8")

    # 2. Copy official figures
    if FIGURES_DIR.exists():
        for png in FIGURES_DIR.glob("*.png"):
            shutil.copy2(png, STATIC_FIGS_DIR / png.name)

    engine = SonGuiEngine()
    meta = engine.get_metadata()
    benchmarks = engine.get_benchmarks()

    # Keep figure list cleanly matched to copied PNGs
    (STATIC_DATA_DIR / "meta.json").write_text(json.dumps(meta, separators=(",", ":")), encoding="utf-8")
    (STATIC_DATA_DIR / "benchmarks.json").write_text(
        json.dumps(benchmarks, separators=(",", ":")), encoding="utf-8"
    )

    # 3. Export compact gain banks (all 12 layouts, 5 sig figs)
    banks_out: dict[str, dict] = {}
    for lay in meta["layouts"]:
        seed = int(lay["seed"])
        bank, ue_xy = engine._get_bank(seed)
        banks_out[str(seed)] = {
            "ue_xy": [[round(float(x), 2), round(float(y), 2)] for x, y in ue_xy],
            "tilts": {
                str(int(t)): [
                    [float(f"{val:.5g}") for val in row]
                    for row in np.asarray(bank[float(t)], dtype=np.float64)
                ]
                for t in TILT_LEVELS
            },
        }
    (STATIC_DATA_DIR / "gain_banks.json").write_text(
        json.dumps(banks_out, separators=(",", ":")), encoding="utf-8"
    )

    # 4. Export PyTorch RL policies + Detector v3 diagnostics across canonical scenarios
    scenarios = _canonical_scenarios()
    default_tilts = np.full(NUM_CELLS, DEFAULT_TILT_DEG, dtype=np.float32)
    default_powers = np.full(NUM_CELLS, DEFAULT_POWER_DBM, dtype=np.float32)
    test_seed_set = {int(s) for s in GAIN_BANK_TEST_SEEDS}

    policies_out: dict[str, dict] = {}
    detectors_out: dict[str, dict] = {}

    for lay in meta["layouts"]:
        lseed = int(lay["seed"])
        bank, _ = engine._get_bank(lseed)
        kpi_healthy = compute_kpis(mix_gain_bank(bank, default_tilts), default_tilts, default_powers)

        # Export all 5 agent seeds for Test layouts (201-203), and primary seed 42 for Train/Val layouts
        agent_seeds = [int(s) for s in meta["agent_seeds"]] if lseed in test_seed_set else [42]
        policies_out[str(lseed)] = {}
        detectors_out[str(lseed)] = {}

        for sc_key, sc_states in scenarios:
            ctrl_mask = np.array([s != "healthy" for s in sc_states], dtype=bool)
            k_bef = compute_kpis(
                mix_gain_bank(bank, default_tilts),
                default_tilts,
                np.where(
                    ctrl_mask,
                    np.where(np.array(sc_states) == "partial", DEFAULT_POWER_DBM - 20.0, -100.0),
                    default_powers,
                ).astype(np.float32),
            )
            if DETECTOR_V3_PATH.exists():
                det_diag, _ = engine._run_detector_v3(
                    kpi_healthy, k_bef, sc_states, noise_db=1.5, noise_seed=31415
                )
                detectors_out[str(lseed)][sc_key] = {
                    k: v
                    for k, v in det_diag.items()
                    if k != "detector_ms"
                }

        full_budget_scenarios = {"healthy", "sc_1", "fs_1", "double_cell", "partial"}
        for aseed in agent_seeds:
            seed_map: dict[str, dict] = {}
            for sc_key, sc_states in scenarios:
                ctrl_mask = np.array([s != "healthy" for s in sc_states], dtype=bool)
                entry: dict[str, object] = {}

                if (REPO_ROOT / "models" / "ppo_son_agent.zip").exists():
                    k_v1, _ = engine._run_ppo_v1(bank, ctrl_mask, sc_states, 20.0)
                    entry["ppo_v1"] = _pack_tp(k_v1)

                if (REPO_ROOT / "models" / f"ppo_v2_seed{aseed}.zip").exists():
                    k_v2, _ = engine._run_v2_or_sac("ppo_v2", aseed, bank, ctrl_mask, sc_states, 20.0)
                    entry["ppo_v2"] = _pack_tp(k_v2)

                if (REPO_ROOT / "models" / f"sac_v3_seed{aseed}.zip").exists():
                    k_sac, _ = engine._run_v2_or_sac("sac_v3", aseed, bank, ctrl_mask, sc_states, 20.0)
                    entry["sac_v3"] = _pack_tp(k_sac)

                if (REPO_ROOT / "models" / f"ppo_v3_seed{aseed}.zip").exists():
                    trace_pairs, best_k6 = _extract_ppo_v3_trace_and_best(
                        engine, aseed, bank, ctrl_mask, sc_states, 20.0
                    )
                    entry["ppo_trace"] = trace_pairs

                    if lseed == 201 and aseed == 42 and sc_key in full_budget_scenarios:
                        ppo_snaps, _, _ = engine._run_ppo_v3_budget_checkpoints(
                            lseed, aseed, bank, ctrl_mask, sc_states, 20.0, ue_density_pct=100
                        )
                        entry["ppo_v3"] = {str(b): _pack_tp(ppo_snaps[b]) for b in PPO_BUDGETS}

                        hyb_snaps = engine._run_hybrid_checkpoints(
                            lseed, aseed, bank, ctrl_mask, sc_states, 20.0, ue_density_pct=100
                        )
                        entry["hybrid"] = {
                            str(b): _pack_tp(hyb_snaps[b]) for b in HYBRID_BUDGETS if b != 6
                        }
                    else:
                        entry["ppo_v3"] = {"6": _pack_tp(best_k6)}

                seed_map[sc_key] = entry
            policies_out[str(lseed)][str(aseed)] = seed_map
        print(f"Exported policies for layout seed {lseed} (seeds={agent_seeds})", flush=True)

    (STATIC_DATA_DIR / "rl_policies.json").write_text(
        json.dumps({"policies": policies_out, "detectors": detectors_out}, separators=(",", ":")),
        encoding="utf-8",
    )

    total_bytes = sum(p.stat().st_size for p in SITE_DIR.rglob("*") if p.is_file())
    print(f"Built static GitHub Pages bundle at {SITE_DIR} ({total_bytes / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    main()
