"""Validation helpers for PPO v3 (Phase N).

Rollouts are deterministic and use only the validation layouts ``401-403``
during development. ``rollout_v3`` reports both the last-step configuration and
the best configuration seen among the 5 evaluations (N5).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from son.baselines import build_outage_scenarios
from son.config import DATA_DIR, DEFAULT_POWER_DBM, DEFAULT_TILT_DEG, TABLES_DIR, VAL_SEEDS
from son.envs_v3 import SonCompensationEnvV3
from son.gain_bank import load_gain_bank

METRIC_COLS = [
    "qos_outage_pct",
    "rlf_pct",
    "mean_sinr_db",
    "p05_sinr_db",
    "p50_sinr_db",
    "throughput_mbps",
]


def rollout_v3(
    model: Any,
    gain_bank: Mapping[float, np.ndarray],
    failed_mask: np.ndarray,
    reward: str = "a",
    max_steps: int = 5,
    start_tilt_deg: float = DEFAULT_TILT_DEG,
    start_power_dbm: float = DEFAULT_POWER_DBM,
    ue_fraction: float | None = None,
    ue_indices: np.ndarray | None = None,
    physical_failed_mask: np.ndarray | None = None,
    deterministic: bool = True,
    action_mode: str = "discrete",
    obs_mode: str = "rich",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one deterministic PPO v3 episode.

    Returns:
        ``(last_info, best_snapshot)`` where ``best_snapshot`` contains the KPI
        dict and the tilt/power configuration with the lowest QoS outage.
    """
    env = SonCompensationEnvV3(
        [gain_bank],
        max_steps=max_steps,
        reward=reward,
        start_tilt_deg=start_tilt_deg,
        start_power_dbm=start_power_dbm,
        action_mode=action_mode,
        obs_mode=obs_mode,
    )
    obs, _ = env.reset(
        options={
            "bank_idx": 0,
            "failed_mask": np.asarray(failed_mask, dtype=bool),
            "physical_failed_mask": (
                None if physical_failed_mask is None else np.asarray(physical_failed_mask, dtype=bool)
            ),
            "start_tilt_deg": start_tilt_deg,
            "start_power_dbm": start_power_dbm,
            "ue_fraction": ue_fraction,
            "ue_indices": None if ue_indices is None else np.asarray(ue_indices, dtype=np.int64),
        }
    )
    last: dict[str, Any] | None = None
    for _ in range(env.max_steps):
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, _, _, _, last = env.step(action)
    assert last is not None
    best = env.best_snapshot()
    return last, best


def evaluate_models_on_split(
    models: Mapping[int, Any],
    split_seeds: Sequence[int] = VAL_SEEDS,
    reward: str = "a",
    start_tilt_deg: float = DEFAULT_TILT_DEG,
    start_power_dbm: float = DEFAULT_POWER_DBM,
    ue_fraction: float | None = None,
    action_mode: str = "discrete",
    obs_mode: str = "rich",
) -> pd.DataFrame:
    """Evaluate each model on every scenario of every layout in ``split_seeds``."""
    scenarios = build_outage_scenarios()
    rows: list[dict[str, Any]] = []
    for layout_seed in split_seeds:
        bank, _ = load_gain_bank(DATA_DIR / f"gain_bank_seed{layout_seed}.npz")
        for outage_type, scenario, mask in scenarios:
            for agent_seed, model in models.items():
                last, best = rollout_v3(
                    model,
                    bank,
                    mask,
                    reward=reward,
                    start_tilt_deg=start_tilt_deg,
                    start_power_dbm=start_power_dbm,
                    ue_fraction=ue_fraction,
                    action_mode=action_mode,
                    obs_mode=obs_mode,
                )
                for method, kpi in (("ppo_v3_last", last), ("ppo_v3_best5", best["kpi"])):
                    row = {
                        "layout_seed": int(layout_seed),
                        "outage_type": outage_type,
                        "scenario": scenario,
                        "method": method,
                        "agent_seed": int(agent_seed),
                    }
                    for col in METRIC_COLS:
                        row[col] = float(kpi[col])
                    rows.append(row)
    return pd.DataFrame(rows)


def summarize_models(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Per-seed average over layouts/scenarios, then mean ± std across agent seeds."""
    per_seed = raw_df.groupby(["outage_type", "method", "agent_seed"], as_index=False)[
        METRIC_COLS
    ].mean()
    rows = []
    for (outage_type, method), grp in per_seed.groupby(["outage_type", "method"]):
        row = {"outage_type": outage_type, "method": method, "n_agent_seeds": int(len(grp))}
        for col in METRIC_COLS:
            row[f"{col}_mean"] = round(float(grp[col].mean()), 3)
            row[f"{col}_std"] = round(float(grp[col].std(ddof=1)), 3) if len(grp) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def pretty_summary(summary_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in summary_df.iterrows():
        def fmt(col: str) -> str:
            if r["n_agent_seeds"] > 1:
                return f"{r[col + '_mean']:.2f} ± {r[col + '_std']:.2f}"
            return f"{r[col + '_mean']:.2f}"

        rows.append(
            {
                "Outage": r["outage_type"],
                "Method": r["method"],
                "QoS Outage (%)": fmt("qos_outage_pct"),
                "Mean SINR (dB)": fmt("mean_sinr_db"),
                "P5 SINR (dB)": fmt("p05_sinr_db"),
                "Throughput (Mbps)": fmt("throughput_mbps"),
            }
        )
    return pd.DataFrame(rows)


def load_val_reference(budget: int = 5) -> dict[str, dict[str, float]]:
    """Classical validation reference rows at ``budget`` evaluations (Phase M CSV)."""
    path = TABLES_DIR / "budget_curve_val.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    df = df[df["budget"] == int(budget)]
    out: dict[str, dict[str, float]] = {}
    for method, grp in df.groupby("method"):
        for outage_type, g2 in grp.groupby("outage_type"):
            out.setdefault(method, {})[outage_type] = float(g2["qos_outage_pct"].mean())
    return out
