"""Train PPO v3 agents with the Phase N discrete-action environment.

This module only *creates* new artifacts (``models/ppo_v3_*.zip``,
``results/runs/*_ppo_v3_*``); it never touches the frozen v1/v2 files.
Development and model selection use validation layouts ``401-403`` only.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from son.config import (
    DATA_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    RUNS_DIR,
    SEEDS,
    TRAIN_SEEDS_V3,
    assert_no_test_seeds,
)
from son.envs_v3 import REWARD_OPTIONS, SonCompensationEnvV3
from son.gain_bank import load_gain_bank

DEFAULT_STEPS_V3 = 500_000
DEFAULT_N_ENVS = 8
DEFAULT_NET_ARCH = (128, 128)


def linear_schedule(initial_value: float):
    """Linear learning-rate decay from ``initial_value`` to 0 (SB3 convention)."""

    def func(progress_remaining: float) -> float:
        return float(initial_value) * float(progress_remaining)

    return func


def _make_env(
    bank_list,
    reward: str,
    double_outage_prob: float,
    monitor_path: Path | None = None,
    action_mode: str = "discrete",
    obs_mode: str = "rich",
):
    def _init():
        env = SonCompensationEnvV3(
            bank_list,
            reward=reward,
            double_outage_prob=double_outage_prob,
            action_mode=action_mode,
            obs_mode=obs_mode,
        )
        if monitor_path is not None:
            from stable_baselines3.common.monitor import Monitor

            env = Monitor(env, filename=str(monitor_path))
        return env

    return _init


def train_v3(
    seed: int,
    steps: int = DEFAULT_STEPS_V3,
    reward: str = "a",
    train_seeds: Sequence[int] = TRAIN_SEEDS_V3,
    out_path: Path | None = None,
    force: bool = False,
    n_envs: int = DEFAULT_N_ENVS,
    net_arch: Sequence[int] = DEFAULT_NET_ARCH,
    learning_rate: float = 3e-4,
    n_steps: int = 1024,
    batch_size: int = 256,
    ent_coef: float = 0.01,
    double_outage_prob: float = 0.0,
    run_tag: str = "",
    action_mode: str = "discrete",
    obs_mode: str = "rich",
) -> tuple[Path, Path]:
    """Train one PPO v3 model on CPU, log Monitor episodes, save the model."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    train_seeds = tuple(int(s) for s in train_seeds)
    assert_no_test_seeds(train_seeds)
    if reward not in REWARD_OPTIONS:
        raise ValueError(f"reward must be one of {REWARD_OPTIONS}")

    out_path = Path(out_path) if out_path is not None else MODELS_DIR / f"ppo_v3_seed{seed}.zip"
    if out_path.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite existing model without --force: {out_path}")

    train_banks = [load_gain_bank(DATA_DIR / f"gain_bank_seed{s}.npz")[0] for s in train_seeds]

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"_{run_tag}" if run_tag else ""
    run_dir = RUNS_DIR / f"{stamp}_ppo_v3{tag}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cfg = {
        "algorithm": "PPO",
        "env": "SonCompensationEnvV3",
        "seed": int(seed),
        "total_timesteps": int(steps),
        "train_bank_seeds": [int(s) for s in train_seeds],
        "reward": reward,
        "action_mode": action_mode,
        "obs_mode": obs_mode,
        "n_envs": int(n_envs),
        "net_arch": [int(x) for x in net_arch],
        "learning_rate": float(learning_rate),
        "learning_rate_schedule": "linear",
        "n_steps": int(n_steps),
        "batch_size": int(batch_size),
        "ent_coef": float(ent_coef),
        "double_outage_prob": float(double_outage_prob),
        "device": "cpu",
        "out_path": str(out_path),
    }
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    # One Monitor on the first env is enough for the learning curve.
    monitor_csv = run_dir / "monitor.csv"
    env_fns = [
        _make_env(
            train_banks,
            reward,
            double_outage_prob,
            monitor_csv if i == 0 else None,
            action_mode=action_mode,
            obs_mode=obs_mode,
        )
        for i in range(int(n_envs))
    ]
    vec_env = DummyVecEnv(env_fns)
    vec_env.seed(int(seed))
    vec_env.reset()

    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=linear_schedule(learning_rate),
        n_steps=int(n_steps),
        batch_size=int(batch_size),
        ent_coef=float(ent_coef),
        policy_kwargs={"net_arch": list(net_arch)},
        verbose=0,
        seed=int(seed),
        device="cpu",
    )
    model.learn(total_timesteps=int(steps))
    model.save(str(out_path))

    summary = {
        "seed": int(seed),
        "steps": int(steps),
        "reward": reward,
        "model_path": str(out_path),
        "monitor_csv": str(monitor_csv),
    }
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    vec_env.close()
    print(f"[ppo_v3 seed={seed} reward={reward}] trained {steps} steps -> {out_path}")
    return out_path, monitor_csv


def plot_learning_curves_v3(monitor_csvs: Sequence[Path], out_png: Path) -> Path:
    """Plot smoothed episode reward from the SB3 Monitor CSVs of the 5 seeds."""
    series = []
    for csv_path in monitor_csvs:
        df = pd.read_csv(csv_path, comment="#")
        series.append(df["r"].rolling(50, min_periods=1).mean().to_numpy())
    min_len = min(len(s) for s in series)
    mat = np.vstack([s[:min_len] for s in series])
    mean_r = mat.mean(axis=0)
    std_r = mat.std(axis=0)
    x = np.arange(1, min_len + 1)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(x, mean_r, color="#0F4C81", linewidth=2.0, label=f"PPO v3 mean ({len(series)} seeds)")
    ax.fill_between(x, mean_r - std_r, mean_r + std_r, color="#0F4C81", alpha=0.2, label="±1 std")
    ax.set_title("PPO v3 Training Learning Curve (discrete actions, rich observation)", fontweight="bold")
    ax.set_xlabel("Episode (5 evaluations each)")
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
    parser = argparse.ArgumentParser(description="Train PPO v3 (Phase N).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS_V3)
    parser.add_argument("--reward", choices=list(REWARD_OPTIONS), default="a")
    parser.add_argument("--action-mode", choices=["discrete", "continuous"], default="discrete")
    parser.add_argument("--obs-mode", choices=["rich", "v2"], default="rich")
    parser.add_argument(
        "--train-seeds", type=int, nargs="+", default=list(TRAIN_SEEDS_V3)
    )
    parser.add_argument("--n-envs", type=int, default=DEFAULT_N_ENVS)
    parser.add_argument("--threads", type=int, default=2, help="Torch/OpenMP CPU threads.")
    parser.add_argument("--double-outage-prob", type=float, default=0.0)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--run-tag", type=str, default="")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(args.threads))
    import torch

    torch.set_num_threads(int(args.threads))

    train_v3(
        seed=args.seed,
        steps=args.steps,
        reward=args.reward,
        train_seeds=args.train_seeds,
        out_path=args.out,
        force=args.force,
        n_envs=args.n_envs,
        double_outage_prob=args.double_outage_prob,
        run_tag=args.run_tag,
        action_mode=args.action_mode,
        obs_mode=args.obs_mode,
    )


if __name__ == "__main__":
    main()
