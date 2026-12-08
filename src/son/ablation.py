"""Phase Q one-factor-at-a-time ablation on the validation layouts.

The reference recipe is the chosen Phase N setup:

    discrete actions + rich 83-dim observation + reward ``b``
    + all 21 training layouts + best-of-5 selection

Each other arm changes exactly one factor. The ``best-of-5`` axis needs no
retraining: it is derived from the same rollout (last step vs best measured
configuration), so it is reported as a paired on/off comparison.

Only validation layouts ``401-403`` are evaluated. Layouts ``201-203`` are
held-out test layouts and are never used here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import pandas as pd

from son.config import GAIN_BANK_TRAIN_SEEDS, TRAIN_SEEDS_V3, VAL_SEEDS, assert_no_test_seeds

# Three training seeds for every arm (<= 5 seeds from config.SEEDS).
ABLATION_SEEDS = (42, 101, 202)
ABLATION_STEPS = 200_000

# One-layout arm uses the first protocol training layout (the original one).
ONE_LAYOUT_SEEDS = (TRAIN_SEEDS_V3[0],)
# Five-layout arm matches the pre-v3 training set.
FIVE_LAYOUT_SEEDS = tuple(GAIN_BANK_TRAIN_SEEDS)

METHODS = ("last", "best5")
OUTAGE_TYPES = ("cell", "site")

METRIC_COLS = (
    "qos_outage_pct",
    "mean_sinr_db",
    "p05_sinr_db",
    "throughput_mbps",
)


@dataclass(frozen=True)
class AblationArm:
    """One row of the one-factor-at-a-time design."""

    arm_id: str
    factor: str
    setting: str
    action_mode: str = "discrete"
    obs_mode: str = "rich"
    reward: str = "b"
    train_seeds: tuple[int, ...] = field(default_factory=lambda: tuple(TRAIN_SEEDS_V3))

    def model_name(self, seed: int) -> str:
        return f"abl_{self.arm_id}_seed{int(seed)}.zip"


def ablation_arms() -> tuple[AblationArm, ...]:
    """Return the full Q design (reference first, one change per other arm)."""
    return (
        AblationArm(
            arm_id="reference",
            factor="reference",
            setting="discrete / rich / b / 21 layouts",
        ),
        AblationArm(
            arm_id="action_continuous",
            factor="actions",
            setting="continuous (18-dim Box)",
            action_mode="continuous",
        ),
        AblationArm(
            arm_id="obs_v2",
            factor="observation",
            setting="old v2 (36-dim)",
            obs_mode="v2",
        ),
        AblationArm(
            arm_id="reward_a",
            factor="reward",
            setting="a (absolute QoS + SINR + TP)",
            reward="a",
        ),
        AblationArm(
            arm_id="reward_c",
            factor="reward",
            setting="c (a + P5 SINR)",
            reward="c",
        ),
        AblationArm(
            arm_id="layouts_1",
            factor="train_layouts",
            setting="1 layout (seed 42)",
            train_seeds=tuple(ONE_LAYOUT_SEEDS),
        ),
        AblationArm(
            arm_id="layouts_5",
            factor="train_layouts",
            setting="5 layouts (42, 101-104)",
            train_seeds=tuple(FIVE_LAYOUT_SEEDS),
        ),
    )


def arm_by_id(arm_id: str) -> AblationArm:
    for arm in ablation_arms():
        if arm.arm_id == arm_id:
            return arm
    raise KeyError(f"unknown ablation arm: {arm_id!r}")


def validate_arms(arms: Sequence[AblationArm] = ()) -> None:
    """Guard the protocol: no test layout may appear in any training list."""
    arms = tuple(arms) if arms else ablation_arms()
    for arm in arms:
        if not arm.train_seeds:
            raise ValueError(f"arm {arm.arm_id!r} has no training layouts")
        assert_no_test_seeds(arm.train_seeds)
    assert_no_test_seeds(VAL_SEEDS)


def summarize_ablation(raw: pd.DataFrame) -> pd.DataFrame:
    """Mean ± std across agent seeds for every arm / method / outage type.

    ``raw`` has one row per (arm, agent_seed, layout, scenario, method).
    """
    required = {"arm_id", "factor", "setting", "agent_seed", "method", "outage_type", *METRIC_COLS}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"raw ablation frame is missing columns: {sorted(missing)}")

    per_seed = (
        raw.groupby(
            ["arm_id", "factor", "setting", "method", "outage_type", "agent_seed"],
            as_index=False,
        )[list(METRIC_COLS)]
        .mean()
    )
    rows = []
    for (arm_id, factor, setting, method, outage_type), grp in per_seed.groupby(
        ["arm_id", "factor", "setting", "method", "outage_type"]
    ):
        row = {
            "arm": arm_id,
            "factor": factor,
            "setting": setting,
            "method": method,
            "outage_type": outage_type,
            "n_seeds": int(grp["agent_seed"].nunique()),
        }
        for col in METRIC_COLS:
            row[f"{col}_mean"] = round(float(grp[col].mean()), 3)
            std = float(grp[col].std(ddof=1)) if len(grp) > 1 else 0.0
            row[f"{col}_std"] = round(std, 3)
        rows.append(row)
    out = pd.DataFrame(rows)
    order = {arm.arm_id: i for i, arm in enumerate(ablation_arms())}
    out["_order"] = out["arm"].map(order)
    out = out.sort_values(["_order", "method", "outage_type"]).drop(columns="_order")
    return out.reset_index(drop=True)


def paired_best_of_5(summary: pd.DataFrame) -> pd.DataFrame:
    """Per-arm QoS difference ``best5 - last`` (negative means best-of-5 helps)."""
    wide = summary.pivot_table(
        index=["arm", "factor", "setting", "outage_type"],
        columns="method",
        values="qos_outage_pct_mean",
    ).reset_index()
    if "last" not in wide or "best5" not in wide:
        raise ValueError("summary needs both 'last' and 'best5' rows")
    wide["best_minus_last_pp"] = (wide["best5"] - wide["last"]).round(3)
    return wide


def pretty_ablation(summary: pd.DataFrame) -> pd.DataFrame:
    """Compact Markdown-friendly view: one row per arm/factor/outage."""
    rows = []
    for _, r in summary.iterrows():
        rows.append(
            {
                "Factor": r["factor"],
                "Setting": r["setting"],
                "Outage": r["outage_type"],
                "Selection": r["method"],
                "QoS Outage (%)": f"{r['qos_outage_pct_mean']:.2f} ± {r['qos_outage_pct_std']:.2f}",
                "Mean SINR (dB)": f"{r['mean_sinr_db_mean']:.2f}",
                "P5 SINR (dB)": f"{r['p05_sinr_db_mean']:.2f}",
                "TP (Mbps)": f"{r['throughput_mbps_mean']:.1f}",
            }
        )
    return pd.DataFrame(rows)


SHORT_LABELS = {
    "reference": "reference\n(discrete/rich/b/21)",
    "action_continuous": "continuous\nactions",
    "obs_v2": "old obs\n(36-dim)",
    "reward_a": "reward a",
    "reward_c": "reward c",
    "layouts_1": "1 training\nlayout",
    "layouts_5": "5 training\nlayouts",
}


def plot_ablation(summary: pd.DataFrame, out_png):
    """Grouped bars: last step vs best-of-5, cell and site panels."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    out_png = str(out_png)
    arms = [a.arm_id for a in ablation_arms() if a.arm_id in set(summary["arm"])]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), sharey=True)
    colors = {"last": "#9DB4CE", "best5": "#0F4C81"}
    width = 0.36

    for ax, outage in zip(axes, OUTAGE_TYPES):
        x = np.arange(len(arms), dtype=float)
        for offset, method in ((-width / 2, "last"), (width / 2, "best5")):
            means, stds = [], []
            for arm in arms:
                row = summary[
                    (summary["arm"] == arm)
                    & (summary["outage_type"] == outage)
                    & (summary["method"] == method)
                ]
                means.append(float(row["qos_outage_pct_mean"].iloc[0]) if len(row) else np.nan)
                stds.append(float(row["qos_outage_pct_std"].iloc[0]) if len(row) else 0.0)
            ax.bar(
                x + offset,
                means,
                width,
                yerr=stds,
                capsize=3,
                color=colors[method],
                label="last step" if method == "last" else "best of 5",
            )
        ref = summary[
            (summary["arm"] == "reference")
            & (summary["outage_type"] == outage)
            & (summary["method"] == "best5")
        ]
        if len(ref):
            ax.axhline(
                float(ref["qos_outage_pct_mean"].iloc[0]),
                color="#C0392B",
                linestyle="--",
                linewidth=1.0,
                alpha=0.8,
                label="reference best-of-5",
            )
        ax.set_title(f"{outage.capitalize()} outages")
        ax.set_ylabel("QoS outage (%)")
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT_LABELS.get(a, a) for a in arms], fontsize=8)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8, framealpha=0.9)

    fig.suptitle(
        "Phase Q ablation on validation layouts 401-403 (3 seeds x 200k steps)",
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    return out_png

