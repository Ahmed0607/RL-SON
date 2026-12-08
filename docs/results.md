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

## 6. PPO v3 — Discrete Actions, Rich Observation, 5 Seeds (`results/tables/val_sweep_ppo_v3.md`)

The v3 agent chooses one of 5 tilt levels and one of 6 power levels per cell (`MultiDiscrete([5]*9+[6]*9)`), sees an 83-dim observation (failed mask, tilt/power indices, per-cell QoS/load/mean SINR/mean RSRP, step fraction, base QoS, previous action) and is trained on the 21 training layouts only. Reward variant **b** (incremental QoS gain + final bonus) was selected on validation at 200k steps: cell 18.39 / site 20.69, vs variant a 19.58 / 20.56 and variant c 19.41 / 20.69 (`results/tables/val_sweep_reward_summary.csv`). The final run is 5 agent seeds x 500k steps, `DummyVecEnv` with 8 envs, MLP `[128,128]`, `n_steps=1024`, `batch=256`, `ent_coef=0.01`, linear LR from `3e-4`.

| Outage | PPO last-step | PPO best-of-5 (6 evals) | Mean SINR | P5 SINR | Throughput |
|:--|--:|--:|--:|--:|--:|
| cell | 20.93 +/- 0.74 | **19.00 +/- 0.51** | 11.56 +/- 0.24 | 0.26 +/- 0.15 | 310.80 +/- 6.85 |
| site | 23.27 +/- 0.77 | **22.17 +/- 0.52** | 7.41 +/- 0.09 | -38.59 +/- 0.16 | 250.91 +/- 7.35 |

Best-of-5 is the fair 5-evaluation protocol (plus the initial outage measurement = 6 points on the budget curve). At that budget the strongest classical methods on validation are random search at 10 evaluations (27.12% cell) and simulated annealing at 10 evaluations (25.42% site). PPO v3 best-of-5 is **8.1 points better on cell and 3.3 points better on site** than those, and 9.7 / 5.9 points better than random-5. This is the first configuration in the project that wins the equal-budget comparison on validation.

Hybrid (PPO best-of-5 warm start + simulated annealing, `results/tables/budget_curve_hybrid_val.md`):

| Total evaluations | 6 (PPO) | 26 | 51 | 96 | 206 |
|:--|--:|--:|--:|--:|--:|
| cell QoS outage % | 19.00 | 16.63 | 15.10 | 12.82 | **10.91** |
| site QoS outage % | 22.17 | 19.59 | 18.54 | 17.17 | **16.12** |

Against SA-2000 (8.98% cell / 14.69% site) the hybrid at 206 evaluations is **+1.92 points on cell and +1.43 points on site**. The Phase N target was "within +1.5 points using <=200 evaluations": it is met on site and missed by 0.42 points on cell. Reported as measured, not rounded into the target.

## 7. Fault Detector v3 — Partial Faults, Noise and Context Features (`results/tables/detector_v3_val.md`)

Phase O rebuilds the detector on the same scene and gain banks but with non-trivial faults: single-cell outage, full-site outage, **partial power reduction** of 6/10/20 dB on one cell, a random **double-cell outage**, plus healthy. Per-cell labels are `healthy / failed / partial / degraded_neighbor`. Each measurement uses a random 70-100% subset of the layout's UEs and Gaussian noise of +/-1.5 dB on RSRP and SINR; labels come from the clean KPI so that noise cannot change the ground truth. The split is strictly by layout seed: train `42,101-104,301-316`, validation `401-403`; layouts `201-203` are not touched.

| Model | Macro-F1 | Accuracy |
|:--|--:|--:|
| Random forest (300 trees) | **0.8925** | 0.9581 |
| Hist gradient boosting | 0.8863 | 0.9566 |
| Extra trees | 0.8862 | 0.9525 |

The selected random forest reaches healthy 0.985 F1, failed 0.893, partial 0.783 and degraded-neighbor 0.909 on validation (`results/tables/detector_v3_val.csv`, confusion matrix `results/figures/detector_v3_confusion_matrix.png`).

Exact mask match (`results/tables/detector_v3_mask_match_val.md`, % of scenarios where the whole 9-cell mask is correct):

| Noise | Fault type | Failed mask exact | Control mask exact |
|--:|:--|--:|--:|
| 0 dB | healthy | 94.4 | 66.7 |
| 0 dB | single-cell | 57.4 | 94.4 |
| 0 dB | site | 100.0 | 100.0 |
| 0 dB | partial | 92.0 | 84.0 |
| 0 dB | double | 88.9 | 88.9 |
| 1.5 dB | single-cell | 63.0 | 88.9 |
| 1.5 dB | site | 100.0 | 100.0 |
| 1.5 dB | partial | 88.9 | 88.3 |
| 1.5 dB | double | 91.7 | 92.6 |
| 3 dB | single-cell | 66.7 | 90.7 |
| 3 dB | site | 100.0 | 100.0 |
| 3 dB | partial | 88.3 | 81.5 |
| 3 dB | double | 88.9 | 90.7 |

Two honest observations explain the table:

1. **A 20 dB partial reduction is not observable as different from a full outage.** The cell loses almost all its traffic and its RSRP drops by a large amount whether the power is 28 dBm or -100 dBm. The exact failed-mask match for `-20 dB` partial scenarios falls to 77.8 / 68.5 / 66.7% at 0 / 1.5 / 3 dB noise, while `-6 dB` and `-10 dB` partial scenarios stay at 98-100%; the model labels the strongest partial faults `failed` and some failed cells `partial`. The diagnostic failed-mask match for single-cell outages is therefore only 57-67%, but the *control* mask (failed or partial) is 89-94% correct. The closed loop consumes the control mask, so this mislabeling does not change the safe action.
2. **"Degraded neighbor" is hard because it is a consequence, not a cause.** A neighbouring cell that absorbs traffic can look degraded in SINR/load, while a low-traffic healthy cell with 0 connected UEs looks similar to a failed one. Adding per-layout healthy baselines, delta/ratio features and rank/median context raised macro-F1 from 0.66 (global baseline) to 0.89, but the class boundary remains the noisiest one along with partial.

Closed loop with the noisy (1.5 dB) detector and the 5 PPO v3 seeds on validation (`results/tables/closed_loop_v3_val.csv`):

| Outage | Failed mask exact | Control mask exact | QoS oracle | QoS detected | Gap | QoS strict-mask | Gap |
|:--|--:|--:|--:|--:|--:|--:|--:|
| cell | 59.3 | 100.0 | 19.00 | 19.00 | 0.00 | 19.01 | +0.02 |
| site | 100.0 | 100.0 | 22.17 | 22.17 | 0.00 | 22.17 | 0.00 |

The detector's failed-class misses on single cells do not cost QoS because (a) the env keeps the physically failed cell's power at -100 dBm even when the controller does not know it failed, and (b) the missed cells are labelled `partial`, which is still excluded by the control mask. The strict "failed only" mask is also reported and changes the result by +0.02 points. This is a property of this fault model, not a claim that detector errors never matter: a false alarm on a healthy cell would leave that cell at 48 dBm and is the error direction to watch in Phase P.

## 8. Stress Tests of the Frozen v3 Agent (`results/tables/stress_val.md`)

The five PPO v3 agents are reused **without retraining** on validation layouts 401-403. The in-distribution reference is the standard cell/site protocol at 10 deg / 40 dBm with the oracle mask. `qos_gain_vs_no_action` is measured inside each stress axis, because shrinking the UE set also changes the no-action outage.

| Stress | Setting | Outage | PPO QoS (%) | No action (%) | Max power (%) | PPO gain vs no action |
|:--|:--|:--|--:|--:|--:|--:|
| in-distribution | default | cell | 19.00 +/- 4.37 | 38.91 | 36.40 | 19.92 |
| in-distribution | default | site | 22.17 +/- 6.07 | 34.36 | 32.18 | 12.18 |
| double-cell | all 36 pairs | double | **18.79 +/- 4.92** | 35.72 | 32.79 | 16.93 |
| UE density | 50% subset | cell | 19.16 +/- 4.93 | 38.64 | 36.70 | 19.48 |
| UE density | 50% subset | site | 20.81 +/- 6.05 | 34.09 | 32.83 | 13.28 |
| UE density | 75% subset | cell | 19.11 +/- 4.59 | 39.43 | 37.15 | 20.32 |
| UE density | 75% subset | site | 21.37 +/- 6.66 | 34.87 | 32.99 | 13.50 |
| start config | 10 deg / 43 dBm | cell | 19.30 +/- 4.29 | 38.02 | 36.40 | 18.71 |
| start config | 10 deg / 43 dBm | site | 22.20 +/- 5.99 | 33.84 | 32.18 | 11.65 |
| detector noise | 0 dB | cell | 19.17 +/- 4.60 | 39.49 | 37.21 | 20.32 |
| detector noise | 0 dB | site | 21.37 +/- 6.66 | 34.87 | 32.99 | 13.50 |
| detector noise | 1.5 dB | cell | 19.17 +/- 4.60 | 39.49 | 37.21 | 20.32 |
| detector noise | 1.5 dB | site | 21.37 +/- 6.66 | 34.87 | 32.99 | 13.50 |
| detector noise | 3 dB | cell | 19.17 +/- 4.60 | 39.49 | 37.21 | 20.32 |
| detector noise | 3 dB | site | 21.37 +/- 6.66 | 34.87 | 32.99 | 13.50 |

Reading the table:

1. **Double-cell outages are not a failure mode for this agent**: 18.79% is the same as in-distribution single-cell (19.00%). The oracle sees both masks, so the policy can still act on the 7 healthy cells. This does not mean two simultaneous faults are harmless — no action gives 35.72% — only that the agent generalises to them without retraining.
2. **UE density, start configuration and detector noise degrade QoS by at most 0.4 points** (site density even improves it by 1.4 points because the subset excludes the worst UEs). The detector-noise axis uses a fixed 75% UE subset (the subsets in the detector's own training data); the same subset explains why the 75% density rows and noise rows coincide.
3. **The detector-noise rows are exactly flat between 0 and 3 dB.** This was verified directly: for all 36 validation (layout x scenario) combinations both at 100% and 75% UEs, the closed-loop *control mask* is identical at 0, 1.5 and 3 dB. The diagnostic 4-class labels do change (see the mask-match table in section 7), but the failed/partial control decision does not, because the failed cells have near-zero load and a >30 dB RSRP drop. The flat rows are a real result, not a repeated cache.
4. All stressors leave the agent at 16-20 points better than no action, so the Phase N conclusion is not an artefact of the default start configuration.

## 9. Phase Q Ablation on Validation Layouts (`results/tables/ablation_val.md`)

Seven arms change exactly one factor from the reference recipe (discrete actions, 83-dim observation, reward b, 21 training layouts); each arm is trained for 200k steps with three agent seeds (42, 101, 202) and evaluated only on validation layouts 401-403. At 200k steps the reference reaches **18.48 +/- 0.31% cell / 20.95 +/- 0.44% site** with best-of-5 selection, so these numbers are not directly comparable to the frozen 500k agents of Phase N; all comparisons below are like-for-like within the ablation. Switching to continuous actions leaves QoS essentially unchanged (**18.57 / 20.99**, i.e. +0.09 / +0.04 pt), so the discrete `MultiDiscrete` parameterisation is not the limiting factor; its main effect is a better last-step policy (18.97 / 21.58) that best-of-5 selection then largely equalises. Replacing the 83-dim observation with the old 36-dim vector costs 0.63 pt on cell at best-of-5 (19.11) and 1.97 pt at the last step, the largest single-factor cell degradation in the study, while the site difference at best-of-5 is only 0.08 pt. Reward variants are indistinguishable at this budget: a gives 18.77 / 20.90 and c 18.76 / 21.07 versus b 18.48 / 20.95, all inside one seed standard deviation, which does not reproduce the single-seed 200k ordering that selected reward b in Phase N — b remains a defensible default, not a demonstrated improvement. Training-layout diversity matters mainly for site outages: 5 layouts gives 19.26 / 22.01 and 1 layout 19.40 / 21.07 versus 18.48 / 20.95 for 21 layouts (+0.78 / +1.06 and +0.92 / +0.12 pt), so the one-layout arm is not clearly worse than five on cell and only the full 21-layout set separates on site. Best-of-5 is the one consistently helpful ingredient in every arm (best minus last from -0.34 to -2.34 pt), and it helps most where the last-step policy is weakest (old observation -2.34 cell, 5 layouts -1.87 site).

## 10. Final Test Evaluation on Layouts 201-203 (`results/tables/final_comparison.md`, `final_bootstrap.md`)

The frozen models were evaluated **once** on the test layouts 201-203, all 12 outage scenarios, with the exact baselines and budgets used on validation; `results/tables/final_manifest.json` records the SHA-256 hashes of the five PPO models and detector v3. QoS outage (%) is:

| Method | Cell | Site |
|---|---:|---:|
| no action | 35.62 | 35.22 |
| max power | 34.63 | 33.81 |
| greedy tilt | 28.08 | 29.99 |
| random search, 2000 evaluations | 14.57 | 18.59 |
| simulated annealing, 2000 evaluations | **8.27** | **15.29** |
| PPO v3 last step (5 seeds) | 19.22 +/- 0.51 | 23.83 +/- 0.30 |
| PPO v3 best-of-5 (5 seeds) | 17.02 +/- 1.00 | 21.68 +/- 0.96 |
| hybrid PPO + annealing, 26 evaluations | 14.81 +/- 1.00 | 19.48 +/- 0.68 |
| hybrid PPO + annealing, 51 evaluations | 13.20 +/- 0.81 | 17.90 +/- 0.70 |
| hybrid PPO + annealing, 96 evaluations | 11.39 +/- 0.93 | 16.67 +/- 0.94 |
| hybrid PPO + annealing, 206 evaluations | 9.66 +/- 0.53 | 15.39 +/- 0.35 |

The paired bootstrap over (layout x scenario) is decisive in both directions. PPO v3 best-of-5 is **worse** than random-2000 by +2.46 pt cell (95% CI 1.68 to 3.22) and +3.09 pt site (1.67 to 4.66), and worse than SA-2000 by +8.76 pt cell (7.22 to 10.31) and +6.40 pt site (3.95 to 8.39). The hybrid at 206 evaluations is **better** than random-2000 by -4.91 pt cell (-5.46 to -4.34) and -3.21 pt site (-4.34 to -2.10), but compared with SA-2000 it is +1.40 pt worse on cell (0.56 to 2.20) and statistically indistinguishable on site (+0.10, CI -1.46 to 1.50). At 26 evaluations the hybrid ties random-2000 on cell (+0.24, CI -0.35 to 0.87) and is slightly worse on site (+0.89, CI 0.02 to 1.98), while PPO alone is better than random search and simulated annealing at 5 and 10 evaluations (`final_budget.md`); greedy tilt, max power and no action are covered by the full-budget values in `final_comparison.md`, where all three are worse than PPO. The honest summary is therefore: PPO gives a good configuration with about 6 network evaluations; it does not beat a 2,000-evaluation classical search, and the hybrid closes most but not all of the gap.

The closed loop with detector v3 at 1.5 dB noise and a fixed 75% UE subset gives oracle 15.70% vs detected 15.53% cell (gap -0.17 pt) and 20.30% vs 20.30% site (gap 0.00); the safe control mask is exact on 92.6% of cell cases and 100% of site cases (the diagnostic failed-only mask is exact on 70.4% of cell cases). Stress axes on the frozen models are consistent with validation: double-cell outages 16.74%, UE 50% 13.82 / 21.27, UE 75% 15.70 / 20.30, start 10 deg / 43 dBm 17.19 / 21.89, and detector noise 0 / 1.5 / 3 dB all 15.90 / 19.97. The detector-noise stress rows differ from the closed-loop detected row (15.53 / 20.30) because both use the same fixed 75% UE subset (`_ue_subset(layout_seed, 0.75)`) but draw the measurement noise from different streams — stress `default_rng(9000 + 10*noise_db + layout_seed)` versus final closed loop `default_rng(31415 + layout_seed)` — which changes the detector control mask only on layout 203 (the only layout where that mask is not exact): comparing `final_stress_raw.csv` with `final_closed_loop.csv` unit by unit shows exactly nine differing (layout x scenario) units, all on layout 203, while the UE-75% stress row equals the closed-loop oracle exactly on all 36 units. Every stress row remains 15-20 points better than no action, and no stress axis reverses the ranking above.
