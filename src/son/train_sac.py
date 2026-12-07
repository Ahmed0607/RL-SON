"""Train SAC v3 compensation agents on randomized UE-layout gain banks (optional Phase J)."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor

from son.config import (
    DATA_DIR,
    FIGURES_DIR,
    GAIN_BANK_TRAIN_SEEDS,
    MODELS_DIR,
    RUNS_DIR,
    SEEDS,
    TILT_LEVELS,
    assert_no_test_seeds,
)
from son.envs import SonCompensationEnv
from son.gain_bank import load_gain_bank

DEFAULT_STEPS = 150_000

SAC_HYPERPARAMS = {
    "learning_rate": 3e-4,
    "buffer_size": 300_000,
    "learning_starts": 5_000,
    "batch_size": 128,
    "tau": 0.005,
    "gamma": 0.99,
    "train_freq": 2,
    "gradient_steps": 1,
    "ent_coef": "auto",
    "net_arch": [128, 128],
    "device": "cpu",
}


def train_single_seed(
    seed: int,
    total_timesteps: int = DEFAULT_STEPS,
    train_bank_seeds: Sequence[int] = GAIN_BANK_TRAIN_SEEDS,
    out_path: Path | None = None,
    force: bool = False,
    threads: int = 0,
) -> tuple[Path, Path]:
    """Train one SAC v3 model on CPU and log Monitor episodes to results/runs/."""
    train_bank_seeds = tuple(train_bank_seeds)
    assert_no_test_seeds(train_bank_seeds)
    if out_path is None:
        out_path = MODELS_DIR / f"sac_v3_seed{seed}.zip"
    out_path = Path(out_path)
    if out_path.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite existing model without --force: {out_path}")

    if threads and threads > 0:
        torch.set_num_threads(int(threads))

    train_banks = [load_gain_bank(DATA_DIR / f"gain_bank_seed{s}.npz")[0] for s in train_bank_seeds]

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = RUNS_DIR / f"{stamp}_sac_v3_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cfg = {
        "algorithm": "SAC",
        "seed": int(seed),
        "total_timesteps": int(total_timesteps),
        "train_bank_seeds": [int(s) for s in train_bank_seeds],
        "tilt_levels": list(TILT_LEVELS),
        **SAC_HYPERPARAMS,
        "threads": int(threads),
        "out_path": str(out_path),
    }
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    env = Monitor(SonCompensationEnv(train_banks), filename=str(run_dir / "monitor.csv"))
    env.reset(seed=seed)

    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=SAC_HYPERPARAMS["learning_rate"],
        buffer_size=SAC_HYPERPARAMS["buffer_size"],
        learning_starts=SAC_HYPERPARAMS["learning_starts"],
        batch_size=SAC_HYPERPARAMS["batch_size"],
        tau=SAC_HYPERPARAMS["tau"],
        gamma=SAC_HYPERPARAMS["gamma"],
        train_freq=SAC_HYPERPARAMS["train_freq"],
        gradient_steps=SAC_HYPERPARAMS["gradient_steps"],
        ent_coef=SAC_HYPERPARAMS["ent_coef"],
        policy_kwargs=dict(net_arch=SAC_HYPERPARAMS["net_arch"]),
        verbose=0,
        seed=seed,
        device="cpu",
    )
    model.learn(total_timesteps=int(total_timesteps))
    model.save(str(out_path))

    ep_rewards = env.get_episode_rewards()
    summary = {
        "seed": int(seed),
        "algorithm": "SAC",
        "episodes": len(ep_rewards),
        "mean_last_50_reward": float(np.mean(ep_rewards[-50:])) if ep_rewards else 0.0,
        "model_path": str(out_path),
        "run_dir": str(run_dir),
    }
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[seed={seed}] trained {total_timesteps} steps ({len(ep_rewards)} eps) | "
        f"last-50 mean reward={summary['mean_last_50_reward']:.2f} | saved {out_path}",
        flush=True,
    )
    return out_path, run_dir / "monitor.csv"


def plot_learning_curves_sac(
    monitor_csvs: Sequence[Path],
    out_png: Path = FIGURES_DIR / "learning_curve_sac_v3.png",
) -> Path:
    """Plot smoothed mean ± std episode reward across SAC training seeds."""
    series_list = []
    min_len = None
    for csv_path in monitor_csvs:
        df = pd.read_csv(csv_path, comment="#")
        smoothed = df["r"].rolling(50, min_periods=1).mean().to_numpy()
        series_list.append(smoothed)
        min_len = len(smoothed) if min_len is None else min(min_len, len(smoothed))

    assert min_len is not None and min_len > 0
    mat = np.vstack([s[:min_len] for s in series_list])
    mean_r = np.mean(mat, axis=0)
    std_r = np.std(mat, axis=0)
    x = np.arange(1, min_len + 1)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(x, mean_r, color="#8E44AD", linewidth=2.0, label=f"SAC v3 mean ({len(series_list)} seeds)")
    ax.fill_between(x, mean_r - std_r, mean_r + std_r, color="#8E44AD", alpha=0.2, label="±1 std")
    ax.set_title("SAC v3 Training Learning Curve (QoS + SINR + Throughput Reward)", fontweight="bold")
    ax.set_xlabel("Episode (5 steps each)")
    ax.set_ylabel("Smoothed Episode Reward")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"Saved learning curve: {out_png}")
    return out_png


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SAC v3 5G SON compensation agent.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--all-seeds", action="store_true", help="Train all seeds in config.SEEDS.")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=0, help="Torch CPU threads (0 = library default).")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.all_seeds:
        monitor_files = []
        for s in SEEDS:
            model_path = MODELS_DIR / f"sac_v3_seed{s}.zip"
            if model_path.exists() and not args.force:
                print(f"[seed={s}] skipping existing {model_path}")
                matches = sorted(RUNS_DIR.glob(f"*_sac_v3_seed{s}/monitor.csv"))
                if matches:
                    monitor_files.append(matches[-1])
                continue
            _, m_csv = train_single_seed(
                seed=s,
                total_timesteps=args.steps,
                out_path=model_path,
                force=args.force,
                threads=args.threads,
            )
            monitor_files.append(m_csv)
        if monitor_files:
            plot_learning_curves_sac(monitor_files)
    else:
        train_single_seed(
            seed=args.seed,
            total_timesteps=args.steps,
            out_path=args.out,
            force=args.force,
            threads=args.threads,
        )


if __name__ == "__main__":
    main()
