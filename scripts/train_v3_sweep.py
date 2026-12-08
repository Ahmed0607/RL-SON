"""Phase N3/N4: compare reward variants for PPO v3 on validation layouts.

Trains one short model per reward variant (``a``/``b``/``c``) in parallel, then
evaluates every model on validation layouts ``401-403`` x 12 scenarios and
writes ``results/tables/val_sweep_reward.csv``. No test layout is touched.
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

from son.config import MODELS_DIR, RUNS_DIR, TRAIN_SEEDS_V3, VAL_SEEDS, assert_no_test_seeds  # noqa: E402
from son.evaluate_v3_rl import (  # noqa: E402
    evaluate_models_on_split,
)

VARIANTS = ("a", "b", "c")


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare PPO v3 reward variants on validation.")
    parser.add_argument("--steps", type=int, default=150_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    assert_no_test_seeds(TRAIN_SEEDS_V3)
    assert_no_test_seeds(VAL_SEEDS)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    sweep_dir = RUNS_DIR / f"{stamp}_ppo_v3_reward_sweep"
    log_dir = sweep_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    (sweep_dir / "config.json").write_text(
        json.dumps(
            {
                "phase": "N3 reward comparison",
                "steps": int(args.steps),
                "agent_seed": int(args.seed),
                "variants": list(args.variants),
                "validation_layouts": list(VAL_SEEDS),
                "train_layouts": list(TRAIN_SEEDS_V3),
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

    running = []
    for variant in args.variants:
        out_path = MODELS_DIR / f"ppo_v3_dev_reward{variant}.zip"
        if out_path.exists() and not args.force:
            print(f"[variant={variant}] skipping existing {out_path}", flush=True)
            continue
        log_path = log_dir / f"reward{variant}.log"
        log_file = log_path.open("w", encoding="utf-8")
        cmd = [
            sys.executable,
            "-m",
            "son.train_v3",
            "--seed",
            str(args.seed),
            "--steps",
            str(args.steps),
            "--reward",
            variant,
            "--threads",
            str(args.threads),
            "--out",
            str(out_path),
            "--run-tag",
            f"reward{variant}",
        ]
        if args.force:
            cmd.append("--force")
        proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=log_file, stderr=subprocess.STDOUT)
        running.append((variant, proc, log_file, log_path))
        print(f"[variant={variant}] started (pid={proc.pid}) -> {log_path}", flush=True)

    failures = []
    for variant, proc, log_file, log_path in running:
        code = proc.wait()
        log_file.close()
        status = "OK" if code == 0 else f"FAILED (exit {code})"
        print(f"[variant={variant}] {status}; log: {log_path}", flush=True)
        if code != 0:
            failures.append(variant)
    if failures:
        print(f"Reward sweep failed for variants: {failures}", flush=True)
        return 1

    from stable_baselines3 import PPO

    models = {}
    variant_of = {}
    for variant in args.variants:
        path = MODELS_DIR / f"ppo_v3_dev_reward{variant}.zip"
        if path.exists():
            models[variant] = PPO.load(path, device="cpu")
            variant_of[variant] = variant
    if not models:
        print("No reward-variant models available.", flush=True)
        return 1

    raw_parts = []
    for variant, model in models.items():
        part = evaluate_models_on_split({args.seed: model}, split_seeds=VAL_SEEDS, reward="a")
        part["variant"] = variant
        raw_parts.append(part)
    import pandas as pd

    raw = pd.concat(raw_parts, ignore_index=True)
    out_csv = ROOT / "results" / "tables" / "val_sweep_reward.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(out_csv, index=False, encoding="utf-8")

    summary = summarize_models(raw)
    rows = []
    for (variant, outage_type, method), grp in raw.groupby(
        ["variant", "outage_type", "method"], as_index=False
    ):
        row = {"variant": variant, "outage_type": outage_type, "method": method}
        for col in ["qos_outage_pct", "mean_sinr_db", "p05_sinr_db", "throughput_mbps"]:
            row[f"{col}_mean"] = round(float(grp[col].mean()), 3)
        rows.append(row)
    variant_summary = pd.DataFrame(rows)
    variant_summary.to_csv(out_csv.with_name("val_sweep_reward_summary.csv"), index=False, encoding="utf-8")
    out_csv.with_suffix(".md").write_text(
        variant_summary.to_markdown(index=False) + "\n", encoding="utf-8"
    )
    print(variant_summary.to_markdown(index=False), flush=True)

    # Recommend the reward with the lowest mean QoS outage on best-of-5.
    best = (
        variant_summary[variant_summary["method"] == "ppo_v3_best5"]
        .groupby("variant")["qos_outage_pct_mean"]
        .mean()
        .sort_values()
    )
    print("\nMean QoS outage over cell+site (best-of-5):", flush=True)
    print(best.round(3).to_string(), flush=True)
    if len(best):
        print(f"\nRECOMMENDED_REWARD={best.index[0]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
