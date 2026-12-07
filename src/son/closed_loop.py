"""End-to-end closed-loop SON: Fault Detector v2 -> PPO v2 -> KPIs & street-map demo."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Sequence

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from son.baselines import build_outage_scenarios
from son.config import (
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
    SECTORS_PER_SITE,
    SEEDS,
    SITE_POSITIONS_CLEAN,
    SITES,
    TABLES_DIR,
    TILT_LEVELS,
)
from son.detector import predict_failed_mask
from son.gain_bank import load_gain_bank
from son.kpi import compute_kpis, mix_gain_bank


def run_closed_loop_episode(
    gain_bank: dict[float, np.ndarray],
    true_failed_mask: np.ndarray,
    detector_bundle: dict,
    ppo_model: PPO,
    max_steps: int = 5,
) -> dict:
    """Run closed-loop SON: measure outage KPIs -> detect failed mask -> run PPO v2."""
    tilt_levels = np.asarray(TILT_LEVELS, dtype=np.float32)
    tilts = np.full(NUM_CELLS, DEFAULT_TILT_DEG, dtype=np.float32)
    true_powers = np.full(NUM_CELLS, DEFAULT_POWER_DBM, dtype=np.float32)
    true_powers[true_failed_mask] = FAILED_POWER_DBM

    # Step 0: network experiences outage -> measure KPIs
    kpi_before = compute_kpis(mix_gain_bank(gain_bank, tilts), tilts, true_powers)

    # Fault detector predicts which cells failed (no oracle knowledge!)
    t0 = time.perf_counter()
    pred_classes, pred_failed_mask = predict_failed_mask(detector_bundle, kpi_before)
    det_ms = (time.perf_counter() - t0) * 1000.0

    # PPO v2 uses predicted failed mask in observation, while true failed cells stay off physically
    t1 = time.perf_counter()
    obs_tilts = tilts.copy()
    obs_powers = np.full(NUM_CELLS, DEFAULT_POWER_DBM, dtype=np.float32)
    obs_powers[pred_failed_mask] = FAILED_POWER_DBM
    kpi_cur = kpi_before

    for _ in range(max_steps):
        obs = np.concatenate([
            pred_failed_mask.astype(np.float32),
            np.clip(obs_tilts / 20.0, 0.0, 1.0).astype(np.float32),
            np.where(
                pred_failed_mask,
                -1.0,
                np.clip((obs_powers - POWER_MIN_DBM) / (POWER_MAX_DBM - POWER_MIN_DBM), 0.0, 1.0),
            ).astype(np.float32),
            np.clip(kpi_cur["cell_qos_ratios"], 0.0, 1.0).astype(np.float32),
        ])
        act, _ = ppo_model.predict(obs, deterministic=True)
        act = np.clip(act, -1.0, 1.0)
        t_idx = np.round((act[:NUM_CELLS] + 1.0) / 2.0 * (len(tilt_levels) - 1)).astype(int)
        obs_tilts = tilt_levels[t_idx]
        obs_powers = POWER_MIN_DBM + (act[NUM_CELLS:] + 1.0) / 2.0 * (POWER_MAX_DBM - POWER_MIN_DBM)

        # Physically, true failed cells remain off; predicted failed cells get no compensation command
        phys_powers = obs_powers.copy()
        phys_powers[true_failed_mask] = FAILED_POWER_DBM
        obs_powers[pred_failed_mask] = FAILED_POWER_DBM
        kpi_cur = compute_kpis(mix_gain_bank(gain_bank, obs_tilts), obs_tilts, phys_powers)

    rl_ms = (time.perf_counter() - t1) * 1000.0
    mask_exact = bool(np.array_equal(pred_failed_mask, true_failed_mask))

    return {
        "kpi_before": kpi_before,
        "kpi_after": kpi_cur,
        "pred_classes": pred_classes,
        "pred_failed_mask": pred_failed_mask,
        "mask_exact_match": mask_exact,
        "detector_inference_ms": det_ms,
        "rl_inference_ms": rl_ms,
    }


def evaluate_closed_loop(
    test_seeds: Sequence[int] = GAIN_BANK_TEST_SEEDS,
    ppo_seeds: Sequence[int] = SEEDS,
    detector_path: Path = MODELS_DIR / "fault_detector_v2.pkl",
    out_csv: Path = TABLES_DIR / "closed_loop_heldout.csv",
    force: bool = False,
) -> pd.DataFrame:
    """Evaluate end-to-end closed loop (Detector v2 -> PPO v2) on held-out layouts."""
    if out_csv.exists() and not force:
        print(f"Skipping closed-loop evaluation (exists): {out_csv}")
        return pd.read_csv(out_csv)

    detector_bundle = joblib.load(detector_path)
    ppo_models = {s: PPO.load(MODELS_DIR / f"ppo_v2_seed{s}.zip", device="cpu") for s in ppo_seeds}
    scenarios = build_outage_scenarios()

    rows = []
    for l_seed in test_seeds:
        bank, _ = load_gain_bank(DATA_DIR / f"gain_bank_seed{l_seed}.npz")
        for s_type, s_name, mask in scenarios:
            for a_seed, model in ppo_models.items():
                res = run_closed_loop_episode(bank, mask, detector_bundle, model)
                kb, ka = res["kpi_before"], res["kpi_after"]
                rows.append({
                    "layout_seed": int(l_seed),
                    "outage_type": s_type,
                    "scenario": s_name,
                    "agent_seed": int(a_seed),
                    "mask_exact_match": int(res["mask_exact_match"]),
                    "qos_before_pct": float(kb["qos_outage_pct"]),
                    "qos_after_pct": float(ka["qos_outage_pct"]),
                    "sinr_before_db": float(kb["mean_sinr_db"]),
                    "sinr_after_db": float(ka["mean_sinr_db"]),
                    "tp_before_mbps": float(kb["throughput_mbps"]),
                    "tp_after_mbps": float(ka["throughput_mbps"]),
                    "detector_ms": float(res["detector_inference_ms"]),
                    "rl_ms": float(res["rl_inference_ms"]),
                })

    raw_df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(out_csv, index=False, encoding="utf-8")

    per_seed = raw_df.groupby(["outage_type", "agent_seed"], as_index=False).mean(numeric_only=True)
    summary_rows = []
    for o_type, grp in per_seed.groupby("outage_type"):
        summary_rows.append({
            "Outage": o_type,
            "Mask Exact Match (%)": f"{grp['mask_exact_match'].mean() * 100:.1f}",
            "QoS Before (%)": f"{grp['qos_before_pct'].mean():.2f}",
            "QoS After Closed-Loop (%)": f"{grp['qos_after_pct'].mean():.2f} ± {grp['qos_after_pct'].std(ddof=1):.2f}",
            "SINR Before (dB)": f"{grp['sinr_before_db'].mean():.2f}",
            "SINR After (dB)": f"{grp['sinr_after_db'].mean():.2f} ± {grp['sinr_after_db'].std(ddof=1):.2f}",
            "TP Before (Mbps)": f"{grp['tp_before_mbps'].mean():.2f}",
            "TP After (Mbps)": f"{grp['tp_after_mbps'].mean():.2f} ± {grp['tp_after_mbps'].std(ddof=1):.2f}",
        })
    md_df = pd.DataFrame(summary_rows)
    md_path = out_csv.with_suffix(".md")
    md_path.write_text(md_df.to_markdown(index=False) + "\n", encoding="utf-8")
    print(f"Saved {out_csv} and {md_path}")
    print(md_df.to_markdown(index=False))
    return raw_df


def render_demo_figure(
    fail_target: str = "Site0_Sec1",
    layout_seed: int = 201,
    agent_seed: int = 42,
    out_png: Path = FIGURES_DIR / "demo_Site0_Sec1.png",
) -> Path:
    """Render a street-map demo showing rescued outdoor UEs and before/after KPIs."""
    mask = np.zeros(NUM_CELLS, dtype=bool)
    if fail_target in CELL_NAMES:
        mask[CELL_NAMES.index(fail_target)] = True
    elif fail_target in SITES:
        s_idx = SITES.index(fail_target)
        mask[s_idx * SECTORS_PER_SITE : (s_idx + 1) * SECTORS_PER_SITE] = True
    else:
        raise ValueError(f"Unknown --fail target '{fail_target}'. Use Site0..2 or SiteX_SecY.")

    bank_path = DATA_DIR / f"gain_bank_seed{layout_seed}.npz"
    bank, _ = load_gain_bank(bank_path)
    with np.load(bank_path) as z:
        ue_xy = np.asarray(z["ue_xy_outdoor"])

    detector_bundle = joblib.load(MODELS_DIR / "fault_detector_v2.pkl")
    ppo_model = PPO.load(MODELS_DIR / f"ppo_v2_seed{agent_seed}.zip", device="cpu")
    res = run_closed_loop_episode(bank, mask, detector_bundle, ppo_model)
    kb, ka = res["kpi_before"], res["kpi_after"]

    qos_bef = (kb["sinr_db"] < 3.0) | (kb["serving_rsrp_dbm"] < -100.0)
    qos_aft = (ka["sinr_db"] < 3.0) | (ka["serving_rsrp_dbm"] < -100.0)
    rescued = qos_bef & (~qos_aft)
    still_out = qos_bef & qos_aft
    healthy = ~qos_bef & ~qos_aft

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0))

    # Left: street map with UE status
    ax1.scatter(ue_xy[healthy, 0], ue_xy[healthy, 1], c="#95a5a6", s=35, alpha=0.6, label=f"Healthy ({healthy.sum()})")
    ax1.scatter(ue_xy[still_out, 0], ue_xy[still_out, 1], c="#e74c3c", s=45, edgecolor="black", label=f"Still Outage ({still_out.sum()})")
    ax1.scatter(ue_xy[rescued, 0], ue_xy[rescued, 1], c="#2ecc71", s=70, marker="*", edgecolor="black", label=f"Rescued by PPO v2 ({rescued.sum()})")

    for s_name, (sx, sy, _) in SITE_POSITIONS_CLEAN.items():
        s_idx = SITES.index(s_name)
        s_failed = np.any(mask[s_idx * 3 : (s_idx + 1) * 3])
        ax1.scatter([sx], [sy], c="#c0392b" if s_failed else "#0F4C81", s=160, marker="^", edgecolor="black", zorder=5)
        ax1.text(sx + 5, sy + 5, s_name + (" (FAULT)" if s_failed else ""), fontsize=9, fontweight="bold")

    ax1.set_title(f"Closed-Loop Street Map: {fail_target} Outage (Seed {layout_seed})", fontweight="bold")
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_xlim(-180, 180)
    ax1.set_ylim(-180, 180)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.5)

    # Right: Before vs After KPIs
    metrics = ["QoS Outage (%)", "Mean SINR (dB)", "Throughput (Mbps / 10)"]
    bef_vals = [kb["qos_outage_pct"], kb["mean_sinr_db"], kb["throughput_mbps"] / 10.0]
    aft_vals = [ka["qos_outage_pct"], ka["mean_sinr_db"], ka["throughput_mbps"] / 10.0]
    x = np.arange(len(metrics))
    b1 = ax2.bar(x - 0.18, bef_vals, width=0.35, color="#e74c3c", edgecolor="black", label="Before (Outage)")
    b2 = ax2.bar(x + 0.18, aft_vals, width=0.35, color="#2ecc71", edgecolor="black", label="After Closed-Loop")
    for bar, v in list(zip(b1, bef_vals)) + list(zip(b2, aft_vals)):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics)
    pred_names = [CELL_NAMES[i] for i in np.where(res["pred_failed_mask"])[0]]
    ax2.set_title(f"Detected: {', '.join(pred_names) or 'None'} | Exact={res['mask_exact_match']}", fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend()

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"Saved closed-loop demo figure: {out_png}")
    return out_png


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end closed-loop 5G SON evaluation & demo.")
    parser.add_argument("--fail", type=str, default=None, help="Target cell or site to fail for demo plot (e.g. Site0_Sec1).")
    parser.add_argument("--layout-seed", type=int, default=201)
    parser.add_argument("--agent-seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.fail is not None:
        out_path = args.out or (FIGURES_DIR / f"demo_{args.fail}.png")
        render_demo_figure(args.fail, layout_seed=args.layout_seed, agent_seed=args.agent_seed, out_png=out_path)
    else:
        evaluate_closed_loop(force=args.force)


if __name__ == "__main__":
    main()
