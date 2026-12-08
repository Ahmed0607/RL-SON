# Experimental Protocol and Data-Leakage Controls

This document fixes the layout splits and the evaluation-budget definition used from Phase K onward. It supplements `AGENTS.md`; existing v1/v2/v3 artifacts remain frozen.

## 1. Layout splits

| Split | Layout seeds | Allowed use |
|---|---|---|
| **Train** | `42, 101, 102, 103, 104` (existing) + `301–316` (new, Phase L) = 21 layouts | Training, feature/reward design, augmentation |
| **Validation** | `401, 402, 403` (new, Phase L) | Development: hyperparameter sweeps, early stopping, model selection, ablation/stress plots |
| **Test** | `201, 202, 203` (frozen) | **Only** the final evaluation script `src/son/evaluate_final.py` (Phase R), once, after models are frozen |

### Test-layout rule

Layouts `201–203` must never be used for:

- training or fine-tuning,
- hyperparameter tuning, reward selection or early stopping,
- model selection, threshold selection or variant selection,
- development plots or exploratory analysis.

The existing `results/` files that used `201–203` for v1/v2/v3 are frozen historical artifacts. New phases K–S use validation layouts `401–403` until the single final evaluation in Phase R.

### Code guard

`src/son/config.py` provides:

```python
VAL_SEEDS = (401, 402, 403)
TRAIN_SEEDS_V3 = (42, 101, 102, 103, 104) + tuple(range(301, 317))  # 21 layouts
assert_no_test_seeds(seeds)  # raises ValueError if 201/202/203 is present
```

Every training or sweep entry point calls `assert_no_test_seeds(...)` on its **layout-seed list** before loading data. `tests/test_protocol.py` enforces the split and the guard. Do not pass model/agent seeds to the guard: the agent seed `202` is legitimate and is not a layout seed.

## 2. Evaluation-budget definition

One **network evaluation** is one call that measures the KPIs of one candidate configuration (one tilt/power setting for all 9 cells).

| Method | Evaluations consumed |
|---|---|
| PPO / SAC episode (`SonCompensationEnv`, 5 steps) | 5 |
| Random search of size `N` | `N` |
| Coordinate descent / simulated annealing | Number of candidate configurations evaluated |
| Best-of-many upper bound | Budget passed to the search |
| Hybrid (RL + search) | 6 + extra search evaluations (see below) |

All budget comparisons report QoS outage (%) at equal evaluation counts. Decision latency and wall-clock time are reported separately and never conflated with the number of network evaluations.

### Initial-outage measurement (Phase N7)

The controller must measure the KPIs of the outage **before** choosing an action. From Phase N onward that measurement is counted as one evaluation everywhere:

- A PPO v3 episode therefore costs **6** evaluations on the budget curve (1 initial measurement + 5 policy steps). Its `best-of-5` result is plotted at 6.
- A hybrid run costs **6 + B**, where `B` is the number of simulated-annealing evaluations *after* the PPO configuration (the first of those `B` re-measures the starting configuration).
- Coordinate descent and simulated annealing in Phase M measure the default starting configuration as their evaluation #1. Random search spends the whole budget on random candidates and has no separate initial measurement.

The hybrid curve uses total budgets 26, 51, 96 and 206 (`B = 20, 45, 90, 200`).

## 3. Metrics and statistics

- Primary metric: **QoS outage (%)** = fraction of UEs with `SINR < 3 dB` or `RSRP < -100 dBm`.
- Secondary metrics: mean SINR, 5th/50th-percentile SINR, throughput (Mbps), RLF (%).
- Development results: mean over validation layouts and the 12 outage scenarios; report mean ± std over agent seeds where applicable.
- Final results: mean ± std over 5 training seeds, plus a paired bootstrap 95% CI over `(layout × scenario)` for the difference to `random_search(2000)`.

## 4. Reproducibility rules

- Freeze models before the final test run; the final evaluation may be re-run at most once, only to fix a documented bug, and the reason is recorded in `STATUS.md`.
- Never overwrite `data/`, `models/` or `results/` artifacts; use new versioned names.
- Every number in `README.md`, `docs/REPORT.md` or slides must be traceable to a CSV/Markdown file in `results/tables/`.
