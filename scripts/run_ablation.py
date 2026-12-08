"""Phase Q: run the one-factor-at-a-time ablation on validation layouts.

Trains 7 arms x 3 seeds x 200k PPO steps (missing models only), evaluates every
model on validation layouts 401-403 (12 scenarios each), and writes:

- ``results/tables/ablation_val.csv`` (+ raw and Markdown versions)
- ``results/figures/ablation.png``

Never touches layouts 201-203.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from son.ablation import (  # noqa: E402
    ABLATION_SEEDS,
    ABLATION_STEPS,
    ablation_arms,
    paired_best_of_5,
    plot_ablation,
    pretty_ablation,
    summarize_ablation,
    validate_arms,
)
from son.config import (  # noqa: E402
    FIGURES_DIR,
    MODELS_DIR,
    RUNS_DIR,
    TABLES_DIR,
    VAL_SEEDS,
)
from son.evaluate_v3_rl import evaluate_models_on_split  # noqa: E402

ABLATION_MODELS_DIR = MODELS_DIR / "ppo_v3_ablation"


def _train_one(arm, seed: int, steps: int, threads: int, force: bool) -> tuple[str, int, int]:
    out_path = ABLATION_MODELS_DIR / arm.model_name(seed)
    if out_path.exists() and not force:
        print(f"[{arm.arm_id} seed={seed}] skipping existing {out_path.name}", flush=True)
        return arm.arm_id, seed, 0

    log_dir = RUNS_DIR / "ablation_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{arm.arm_id}_seed{seed}.log"
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    env["MKL_NUM_THREADS"] = str(threads)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")

    cmd = [
        sys.executable,
        "-m",
        "son.train_v3",
        "--seed",
        str(seed),
        "--steps",
        str(steps),
        "--reward",
        arm.reward,
        "--action-mode",
        arm.action_mode,
        "--obs-mode",
        arm.obs_mode,
        "--train-seeds",
        *[str(s) for s in arm.train_seeds],
        "--threads",
        str(threads),
        "--out",
        str(out_path),
        "--run-tag",
        f"ablation_{arm.arm_id}",
    ]
    if force:
        cmd.append("--force")

    with log_path.open("w", encoding="utf-8") as log_file:
        code = subprocess.call(cmd, cwd=str(ROOT), env=env, stdout=log_file, stderr=subprocess.STDOUT)
    status = "OK" if code == 0 else f"FAILED (exit {code})"
    print(f"[{arm.arm_id} seed={seed}] {status}; log: {log_path}", flush=True)
    return arm.arm_id, seed, code


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase Q ablation on validation layouts.")
    parser.add_argument("--steps", type=int, default=ABLATION_STEPS)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(ABLATION_SEEDS))
    parser.add_argument("--arms", nargs="+", default=None, help="Arm ids (default: all).")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    validate_arms()
    arms = list(ablation_arms())
    if args.arms:
        keep = set(args.arms)
        arms = [a for a in arms if a.arm_id in keep]
        if not arms:
            print(f"No known arms in {sorted(keep)}", flush=True)
            return 1

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    sweep_dir = RUNS_DIR / f"{stamp}_ablation_q"
    sweep_dir.mkdir(parents=True, exist_ok=True)
    import json

    (sweep_dir / "config.json").write_text(
        json.dumps(
            {
                "phase": "Q ablation",
                "steps": int(args.steps),
                "agent_seeds": [int(s) for s in args.seeds],
                "validation_layouts": list(VAL_SEEDS),
                "arms": [
                    {
                        "arm_id": a.arm_id,
                        "factor": a.factor,
                        "setting": a.setting,
                        "action_mode": a.action_mode,
                        "obs_mode": a.obs_mode,
                        "reward": a.reward,
                        "train_seeds": list(a.train_seeds),
                    }
                    for a in arms
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    ABLATION_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if not args.skip_train:
        # One missing model per task, limited concurrency to avoid CPU thrash.
        jobs = [(a, s) for a in arms for s in args.seeds]
        with ThreadPoolExecutor(max_workers=max(int(args.workers), 1)) as pool:
            results = list(pool.map(lambda p: _train_one(p[0], p[1], args.steps, args.threads, args.force), jobs))
        failures = [(arm, seed, code) for arm, seed, code in results if code != 0]
        if failures:
            print(f"Training failed: {failures}", flush=True)
            return 1

    from stable_baselines3 import PPO
    import pandas as pd

    raw_parts = []
    for arm in arms:
        models = {}
        for seed in args.seeds:
            path = ABLATION_MODELS_DIR / arm.model_name(seed)
            if not path.exists():
                print(f"[{arm.arm_id}] missing model {path}", flush=True)
                return 1
            models[int(seed)] = PPO.load(path, device="cpu")
        part = evaluate_models_on_split(
            models,
            split_seeds=VAL_SEEDS,
            reward=arm.reward,
            action_mode=arm.action_mode,
            obs_mode=arm.obs_mode,
        )
        part["method"] = part["method"].map({"ppo_v3_last": "last", "ppo_v3_best5": "best5"})
        part["arm_id"] = arm.arm_id
        part["factor"] = arm.factor
        part["setting"] = arm.setting
        part["agent_seed"] = part["agent_seed"].astype(int)
        raw_parts.append(part)
        print(f"[{arm.arm_id}] evaluated {len(part)} rollout rows", flush=True)

    raw = pd.concat(raw_parts, ignore_index=True)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    raw_csv = TABLES_DIR / "ablation_val_raw.csv"
    raw.to_csv(raw_csv, index=False, encoding="utf-8")

    summary = summarize_ablation(raw)
    out_csv = TABLES_DIR / "ablation_val.csv"
    summary.to_csv(out_csv, index=False, encoding="utf-8")

    paired = paired_best_of_5(summary)
    paired.to_csv(TABLES_DIR / "ablation_best_of_5_delta.csv", index=False, encoding="utf-8")

    md = pretty_ablation(summary)
    out_md = out_csv.with_suffix(".md")
    out_md.write_text(md.to_markdown(index=False) + "\n", encoding="utf-8")

    plot_ablation(summary, FIGURES_DIR / "ablation.png")

    print(md.to_markdown(index=False), flush=True)
    print("\nBest-of-5 minus last-step QoS (percentage points):", flush=True)
    print(paired[["arm", "outage_type", "last", "best5", "best_minus_last_pp"]].to_markdown(index=False), flush=True)
    print(f"\nWrote {out_csv}, {raw_csv}, {out_md}, {FIGURES_DIR / 'ablation.png'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
