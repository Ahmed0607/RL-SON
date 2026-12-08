"""Phase N4/N5/N7: train the chosen PPO v3 recipe for 5 seeds and evaluate.

Writes:
- ``models/ppo_v3_seed{seed}.zip``
- ``results/tables/val_sweep_ppo_v3.csv`` (+ ``.md``)
- ``results/figures/learning_curve_ppo_v3.png``
- ``results/tables/budget_curve_hybrid_val.csv`` and ``results/figures/budget_curve_val_v3.png``
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from son.config import FIGURES_DIR, MODELS_DIR, RUNS_DIR, SEEDS, TRAIN_SEEDS_V3, VAL_SEEDS, assert_no_test_seeds  # noqa: E402
from son.evaluate_v3_rl import (  # noqa: E402
    evaluate_models_on_split,
    load_val_reference,
    pretty_summary,
    summarize_models,
)


def _latest_monitor(seed: int) -> Path | None:
    matches = sorted(RUNS_DIR.glob(f"*_ppo_v3_seed{seed}/monitor.csv"))
    return matches[-1] if matches else None


def main() -> int:
    parser = argparse.ArgumentParser(description="Train PPO v3 for 5 seeds and evaluate on validation.")
    parser.add_argument("--steps", type=int, default=500_000)
    parser.add_argument("--reward", default="a", choices=["a", "b", "c"])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-hybrid", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    assert_no_test_seeds(TRAIN_SEEDS_V3)
    assert_no_test_seeds(VAL_SEEDS)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    sweep_dir = RUNS_DIR / f"{stamp}_ppo_v3_sweep"
    log_dir = sweep_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    (sweep_dir / "config.json").write_text(
        json.dumps(
            {
                "phase": "N4 five-seed sweep",
                "reward": args.reward,
                "steps": int(args.steps),
                "agent_seeds": [int(s) for s in args.seeds],
                "validation_layouts": list(VAL_SEEDS),
                "train_layouts": list(TRAIN_SEEDS_V3),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    if not args.skip_train:
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(args.threads)
        env["MKL_NUM_THREADS"] = str(args.threads)
        env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")

        running = []
        for seed in args.seeds:
            out_path = MODELS_DIR / f"ppo_v3_seed{seed}.zip"
            if out_path.exists() and not args.force:
                print(f"[seed={seed}] skipping existing {out_path}", flush=True)
                continue
            log_path = log_dir / f"seed{seed}.log"
            log_file = log_path.open("w", encoding="utf-8")
            cmd = [
                sys.executable,
                "-m",
                "son.train_v3",
                "--seed",
                str(seed),
                "--steps",
                str(args.steps),
                "--reward",
                args.reward,
                "--threads",
                str(args.threads),
            ]
            if args.force:
                cmd.append("--force")
            proc = subprocess.Popen(
                cmd, cwd=str(ROOT), env=env, stdout=log_file, stderr=subprocess.STDOUT
            )
            running.append((seed, proc, log_file, log_path))
            print(f"[seed={seed}] started (pid={proc.pid}) -> {log_path}", flush=True)

        failures = []
        for seed, proc, log_file, log_path in running:
            code = proc.wait()
            log_file.close()
            status = "OK" if code == 0 else f"FAILED (exit {code})"
            print(f"[seed={seed}] {status}; log: {log_path}", flush=True)
            if code != 0:
                failures.append(seed)
        if failures:
            print(f"PPO v3 sweep failed for seeds: {failures}", flush=True)
            return 1

    from stable_baselines3 import PPO

    models = {}
    for seed in args.seeds:
        path = MODELS_DIR / f"ppo_v3_seed{seed}.zip"
        if path.exists():
            models[seed] = PPO.load(path, device="cpu")
    if not models:
        print("No models/ppo_v3_seed*.zip found.", flush=True)
        return 1

    raw = evaluate_models_on_split(models, split_seeds=VAL_SEEDS, reward=args.reward)
    out_csv = ROOT / "results" / "tables" / "val_sweep_ppo_v3.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(out_csv, index=False, encoding="utf-8")

    summary = summarize_models(raw)
    summary_md = pretty_summary(summary)
    out_csv.with_suffix(".md").write_text(summary_md.to_markdown(index=False) + "\n", encoding="utf-8")
    print(summary_md.to_markdown(index=False), flush=True)

    ref = load_val_reference(budget=5)
    print("\nValidation reference at 5 evaluations (Phase M):", flush=True)
    for method, vals in ref.items():
        print(f"  {method}: cell {vals.get('cell', float('nan')):.2f} | site {vals.get('site', float('nan')):.2f}", flush=True)

    monitor_paths = [p for p in (_latest_monitor(s) for s in args.seeds) if p is not None]
    if monitor_paths:
        from son.train_v3 import plot_learning_curves_v3

        plot_learning_curves_v3(monitor_paths, FIGURES_DIR / "learning_curve_ppo_v3.png")

    if not args.skip_hybrid:
        from son.hybrid_v3 import plot_budget_curve_v3, run_hybrid_curve

        hybrid_df = run_hybrid_curve(models, reward=args.reward, force=args.force)
        plot_budget_curve_v3(hybrid_df)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
