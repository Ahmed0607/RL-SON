# Evaluation Results (Held-Out UE Layouts: Seeds 201, 202, 203)

All metrics below are computed on 3 held-out UE layouts (`gain_bank_seed201.npz`, `gain_bank_seed202.npz`, `gain_bank_seed203.npz`) across 9 single-sector outages (`27` cases) and 3 full-site outages (`9` cases). `ppo_v2` and `sac_v3` are reported as **mean ± std** across 5 training seeds (`42, 101, 202, 303, 404`).

## 1. Compensation Comparison (`results/tables/comparison_heldout.md`)

| Outage   | Method        | QoS Outage (%)   | Mean SINR (dB)   | P5 SINR (dB)   | P50 SINR (dB)   | Throughput (Mbps)   |
|:---------|:--------------|:-----------------|:-----------------|:---------------|:----------------|:--------------------|
| cell     | greedy_tilt   | 28.08            | 7.97             | -0.46          | 5.96            | 290.33              |
| cell     | max_power     | 34.63            | 7.72             | -0.60          | 5.65            | 281.09              |
| cell     | no_action     | 35.62            | 7.62             | -0.63          | 5.64            | 277.82              |
| cell     | ppo_v1        | 29.51            | 9.19             | -0.51          | 7.61            | 291.26              |
| cell     | ppo_v2        | 18.28 ± 1.14     | 12.15 ± 0.15     | 0.61 ± 0.18    | 10.88 ± 0.08    | 303.21 ± 9.73       |
| cell     | random_search | 14.57            | 10.66            | 0.63           | 9.45            | 325.00              |
| site     | greedy_tilt   | 29.99            | 2.87             | -43.35         | 6.77            | 233.22              |
| site     | max_power     | 33.81            | 3.51             | -37.73         | 6.79            | 228.02              |
| site     | no_action     | 35.22            | 2.66             | -43.42         | 6.73            | 224.27              |
| site     | ppo_v1        | 20.36            | 8.40             | -38.22         | 12.41           | 235.58              |
| site     | ppo_v2        | 21.08 ± 0.48     | 8.16 ± 0.26      | -38.23 ± 0.12  | 12.65 ± 0.54    | 246.13 ± 8.79       |
| site     | random_search | 18.59            | 6.40             | -38.82         | 10.24           | 240.42              |

## 2. Fault Detector v2 (`results/tables/detector_v2_report.md`)

Evaluated on `son_dataset_v2.csv` (`split == "test"`, held-out layouts `201, 202, 203`):

|              |   precision |   recall |   f1-score |   support |
|:-------------|------------:|---------:|-----------:|----------:|
| 0: Normal    |       0.983 |    0.891 |      0.935 |   845     |
| 1: Failed    |       0.976 |    1     |      0.988 |   162     |
| 2: Degraded  |       0.392 |    0.795 |      0.525 |    73     |
| accuracy     |       0.901 |    0.901 |      0.901 |     0.901 |
| macro avg    |       0.784 |    0.895 |      0.816 |  1080     |
| weighted avg |       0.942 |    0.901 |      0.915 |  1080     |

## 3. End-to-End Closed Loop (`results/tables/closed_loop_heldout.md`)

Detector v2 predicts the 9-dim `failed_mask` from outage KPIs and passes it to PPO v2:

| Outage   |   Mask Exact Match (%) |   QoS Before (%) | QoS After Closed-Loop (%)   |   SINR Before (dB) | SINR After (dB)   |   TP Before (Mbps) | TP After (Mbps)   |
|:---------|-----------------------:|-----------------:|:----------------------------|-------------------:|:------------------|-------------------:|:------------------|
| cell     |                    100 |            35.62 | 18.28 ± 1.14                |               7.62 | 12.15 ± 0.15      |             277.82 | 303.21 ± 9.73     |
| site     |                    100 |            35.22 | 21.08 ± 0.48                |               2.66 | 8.16 ± 0.26       |             224.27 | 246.13 ± 8.79     |

## 4. Optional SAC v3 Comparison (`results/tables/comparison_v3.md`)

SAC v3 was trained on the same five training layouts (`42, 101–104`) for 150,000 steps per seed over the same five seeds (`42, 101, 202, 303, 404`), then evaluated once on held-out layouts `201–203` with the same rollout protocol as PPO v2. It did **not** beat `random_search` or PPO v2 on QoS outage, though it beat `no_action`, `max_power`, and `greedy_tilt` on both single-sector and full-site outages.

| Outage   | Method        | QoS Outage (%)   | Mean SINR (dB)   | P5 SINR (dB)   | P50 SINR (dB)   | Throughput (Mbps)   |
|:---------|:--------------|:-----------------|:-----------------|:---------------|:----------------|:--------------------|
| cell     | no_action     | 35.62            | 7.62             | -0.63          | 5.64            | 277.82              |
| cell     | max_power     | 34.63            | 7.72             | -0.60          | 5.65            | 281.09              |
| cell     | greedy_tilt   | 28.08            | 7.97             | -0.46          | 5.96            | 290.33              |
| cell     | random_search | 14.57            | 10.66            | 0.63           | 9.45            | 325.00              |
| cell     | ppo_v1        | 29.51            | 9.19             | -0.51          | 7.61            | 291.26              |
| cell     | ppo_v2        | 18.28 ± 1.14     | 12.15 ± 0.15     | 0.61 ± 0.18    | 10.88 ± 0.08    | 303.21 ± 9.73       |
| cell     | sac_v3        | 20.60 ± 1.26     | 11.02 ± 0.39     | 0.45 ± 0.09    | 9.67 ± 0.36     | 297.77 ± 6.79       |
| site     | no_action     | 35.22            | 2.66             | -43.42         | 6.73            | 224.27              |
| site     | max_power     | 33.81            | 3.51             | -37.73         | 6.79            | 228.02              |
| site     | greedy_tilt   | 29.99            | 2.87             | -43.35         | 6.77            | 233.22              |
| site     | random_search | 18.59            | 6.40             | -38.82         | 10.24           | 240.42              |
| site     | ppo_v1        | 20.36            | 8.40             | -38.22         | 12.41           | 235.58              |
| site     | ppo_v2        | 21.08 ± 0.48     | 8.16 ± 0.26      | -38.23 ± 0.12  | 12.65 ± 0.54    | 246.13 ± 8.79       |
| site     | sac_v3        | 22.51 ± 0.63     | 7.27 ± 0.42      | -38.43 ± 0.14  | 11.50 ± 0.84    | 243.67 ± 10.51      |

## 5. Equal-Evaluation Budget Curve — Validation Layouts (`results/tables/budget_curve_val.md`)

Every method is compared at the **same number of network evaluations**, on the three validation layouts `401–403` (12 outage scenarios each). A row is *best-so-far*: after `b` evaluations the method keeps the best configuration it has measured so far, so a search that converged early carries its final value forward. These numbers are **not comparable** to the held-out test tables above — different layouts — but `random_search(2000)` lands at 15.79% / 19.03%, close to its test value of 14.57% / 18.59%, so the split is representative.

| Outage | Evaluations | Random search | Coordinate descent | Simulated annealing | Random search, 20k |
|:--|--:|--:|--:|--:|--:|
| cell | 5 | **28.69** | 37.59 | 34.82 | – |
| cell | 50 | 20.52 | 26.18 | 22.82 | – |
| cell | 500 | 16.48 | 15.54 | **10.81** | – |
| cell | 2000 | 15.79 | 15.54 | **8.98** | – |
| cell | 20000 | 13.84 | 15.54 | **7.79** | 13.67 |
| site | 5 | **28.10** | 33.72 | 28.99 | – |
| site | 50 | 21.46 | 25.93 | 21.20 | – |
| site | 500 | 19.54 | 19.54 | **15.33** | – |
| site | 2000 | 19.03 | 19.54 | **14.69** | – |
| site | 20000 | 17.11 | 19.54 | **13.92** | 16.86 |

Four things follow from this curve, and all of them change how the RL result must be framed:

1. **At 5 evaluations, random search is the strongest of the three searches** (28.69% cell / 28.10% site). That is the budget a PPO episode actually uses, so "PPO loses to random search" was never a like-for-like comparison.
2. **From ~500 evaluations upward, simulated annealing dominates**: 8.98% / 14.69% at 2,000 evaluations, i.e. 6.8 / 4.3 points better than random search at the same budget. The reviewer's `random_search(2000)` is therefore not the strongest classical baseline; it is only a strong baseline at small budgets.
3. **Coordinate descent is excellent for single-sector outages** (15.84% at 100 evaluations, converging within ~100–500 evaluations) but **gets stuck on full-site outages** (19.54% floor, no better than random at 500). One-cell moves cannot repair three failed sectors together.
4. **"Best of 20k" is not an upper bound**: a second 20k random draw gives essentially the same result (13.67% / 16.86% vs 13.84% / 17.11%), and simulated annealing at 2,000 evaluations beats it by 5.9 / 2.9 points. The Phase M plan called it a "near-oracle upper bound"; that label is wrong and is not used anywhere in this repo.

Consequence for Phase N: the target to beat on validation layouts is **simulated annealing at 2,000 evaluations (8.98% cell / 14.69% site)**, not `random_search(2000)`, and a hybrid RL + local-search method has to be measured against it at equal budget.
