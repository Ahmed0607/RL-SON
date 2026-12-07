"""Run the SAC v3 5-seed sweep in parallel (one CPU process per seed) and plot curves."""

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

from son.config import (  # noqa: E402
    GAIN_BANK_TRAIN_SEEDS,
    MODELS_DIR,
    RUNS_DIR,
    SEEDS,
    assert_no_test_seeds,
)
from son.train_sac import DEFAULT_STEPS, plot_learning_curves_sac  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Train all SAC v3 seeds in parallel.")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--threads", type=int, default=2, help="Torch CPU threads per seed.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    assert_no_test_seeds(GAIN_BANK_TRAIN_SEEDS)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    sweep_dir = RUNS_DIR / f"{stamp}_sac_v3_sweep"
    log_dir = sweep_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    (sweep_dir / "config.json").write_text(
        json.dumps(
            {
                "algorithm": "SAC",
                "seeds": [int(s) for s in args.seeds],
                "steps": int(args.steps),
                "threads_per_seed": int(args.threads),
                "parallel_processes": len(args.seeds),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(args.threads)
    env["MKL_NUM_THREADS"] = str(args.threads)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")

    running: list[tuple[int, subprocess.Popen, object, Path]] = []
    for seed in args.seeds:
        model_path = MODELS_DIR / f"sac_v3_seed{seed}.zip"
        if model_path.exists() and not args.force:
            print(f"[seed={seed}] skipping existing {model_path}", flush=True)
            continue
        log_path = log_dir / f"seed{seed}.log"
        log_file = log_path.open("w", encoding="utf-8")
        cmd = [
            sys.executable,
            "-m",
            "son.train_sac",
            "--seed",
            str(seed),
            "--steps",
            str(args.steps),
            "--threads",
            str(args.threads),
        ]
        if args.force:
            cmd.append("--force")
        proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=log_file, stderr=subprocess.STDOUT)
        running.append((seed, proc, log_file, log_path))
        print(f"[seed={seed}] started (pid={proc.pid}) -> {log_path}", flush=True)

    failures: list[int] = []
    for seed, proc, log_file, log_path in running:
        code = proc.wait()
        log_file.close()
        status = "OK" if code == 0 else f"FAILED (exit {code})"
        print(f"[seed={seed}] {status}; log: {log_path}", flush=True)
        if code != 0:
            failures.append(seed)

    monitor_files = []
    for seed in args.seeds:
        matches = sorted(RUNS_DIR.glob(f"*_sac_v3_seed{seed}/monitor.csv"))
        if matches:
            monitor_files.append(matches[-1])

    if monitor_files:
        plot_learning_curves_sac(monitor_files)

    if failures:
        print(f"SAC sweep failed for seeds: {failures}", flush=True)
        return 1
    print("SAC v3 sweep finished successfully.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
