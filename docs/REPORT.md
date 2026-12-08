# 5G Self-Healing SON with Reinforcement Learning — Final Report (v3)

**Scope.** A reinforcement-learning controller that compensates a cell or site outage in a
3-site × 3-sector 5G network by changing the transmit power and antenna tilt of the
surviving cells. A machine-learning detector converts measured KPIs into a failed-cell
mask, a PPO agent proposes a configuration in a handful of network evaluations, and a short
simulated-annealing refinement can trade extra evaluations for lower outage.

**Headline (honest).** PPO delivers a good configuration after about **6 network
evaluations**. It **does not** beat a 2,000-evaluation classical search: on the frozen test
layouts 201–203, PPO best-of-5 is **17.02 % cell / 21.68 % site** versus random-2000
**14.57 / 18.59** and simulated annealing-2000 **8.27 / 15.29** (QoS outage %, lower is
better). The paired bootstrap excludes zero in the unfavourable direction. A hybrid
(PPO warm start + simulated annealing) at **206 evaluations** reaches **9.66 / 15.39**:
it is statistically tied with SA-2000 on site but **1.40 pt worse on cell** (95 % CI 0.56
to 2.20). All numbers in this report are copied from `results/tables/*.md` / `*.csv`; the
few arithmetic differences are recorded in `results/tables/phase_s_derived_gaps.csv`.

---

## Abstract

We study outage compensation in a ray-traced 5G network with nine cells (three sites,
three sectors each) at 3.5 GHz / 20 MHz. Failures are single-cell outages, full-site
outages, partial power reductions and double-cell outages. A random-forest detector maps
noisy, partial KPI measurements to a per-cell status and a safe control mask. A PPO agent
then chooses one of five tilt levels and six power levels per cell and is evaluated with a
strict, seed-based protocol: 21 training layouts, three validation layouts (401–403) used
for every development decision, and three test layouts (201–203) touched exactly once by
the final evaluation. At equal evaluation budget PPO beats random search, simulated
annealing, greedy tilt, max power and no action at 5–10 evaluations. This advantage does
not survive at 2,000 evaluations: simulated annealing wins clearly, and the paired
bootstrap confirms the gap (PPO +2.46 pt cell / +3.09 pt site versus random-2000 and
+8.76 / +6.40 versus SA-2000). A hybrid that starts from PPO best-of-5 and anneals closes
most of the gap at 206 evaluations: it beats random-2000 and ties SA-2000 on site, but
remains 1.40 pt behind SA-2000 on cell. The detector-driven closed loop loses **no
measurable** QoS relative to the oracle mask (cell gap −0.17 pt, site gap 0.00 pt), and
frozen agents stay 15–20 points better than no action under double outages, reduced UE
density, a different start configuration and measurement noise. Negative results (SAC, and
PPO versus long classical search) are reported, not hidden.

---

## 1. Problem

A cell or site goes down, and its neighbours must recover as much coverage as possible by
re-pointing tilt and power. The controller observes only measured KPIs; it does not get the
ground-truth failed set. Two questions drive the project:

1. **Can a learned policy produce a good configuration in very few network evaluations?**
   (Each evaluation is an expensive drive-test-like measurement of one candidate
   configuration.)
2. **Does it beat classical per-scenario search at the same budget, and if not, where is
   the honest boundary?**

Primary metric everywhere is **QoS outage (%)** = fraction of UEs with `SINR < 3 dB` or
`RSRP < -100 dBm`. Secondary metrics are mean SINR, 5th-percentile SINR and throughput.

---

## 2. Architecture

```mermaid
flowchart LR
    A["Outage occurs<br/>cell / site / partial / double"] --> B["KPI measurement<br/>RSRP, SINR, load, throughput"]
    B --> C["Fault detector v3<br/>random forest, 4 per-cell classes"]
    C -->|"9-cell control mask<br/>(failed or partial)"| D["PPO v3 policy<br/>MultiDiscrete: 5 tilts × 6 powers / cell"]
    D --> E["Best-of-5 selection<br/>(6 network evaluations)"]
    E --> F{"Optional refinement"}
    F -->|"budget available"| G["Simulated annealing<br/>from the PPO configuration"]
    F -->|"budget exhausted"| H["Apply configuration"]
    G --> H
    H --> I["Measure QoS outage, SINR, throughput"]
    I --> B
```

The production path is detector → control mask → PPO → best-of-5. The hybrid path adds a
short annealing phase for deployments that can afford more evaluations. The detector output
is a **control mask** that marks a cell if it is failed *or* partially degraded; the failed
cell's power remains physically at −100 dBm even if the detector misses it, so a miss does
not create a false healing action on the dead cell.

Figures: `results/figures/detector_v3_confusion_matrix.png`,
`results/figures/budget_curve_val_v3.png`, `results/figures/final_budget.png`,
`results/figures/final_comparison.png`.

---

## 3. Simulator and scenario history

**Simulator.** Sionna ray tracing in the Florence 3D scene, 3.5 GHz, 20 MHz, 52 PRBs.
Site0 at (−75, −55, 38 m), Site1 at (100, −60, 36 m), Site2 at (0, 110, 35 m); sector
azimuths 0°/120°/240°. Tilt levels {0°, 5°, 10°, 15°, 20°}; power range 34–48 dBm; default
10° / 40 dBm; failed cells −100 dBm. Per-layout channel gain banks are cached, so RL and
KPI evaluation need no ray tracing at run time; only building a new layout needs Sionna.

**Scenario history (told honestly).** The first RL attempt used the original tower heights
(38/28/25 m) and all 100 UEs including indoor-trapped users. Under single-cell outages the
outage stayed at **31 % → 31 %**: lower neighbours were shadowed by Florence rooftops and
indoor users stayed out of coverage regardless of tilt or power. The setup was therefore
changed — Site1 and Site2 were raised (36/35 m), the UE set was filtered to outdoor street
users, and the default configuration became 10° / 40 dBm. On the clean scene PPO v1 reduced
full-site outage (`Site0` 29.1 → 14.0, `Site1` 27.9 → 15.1, `Site2` 40.7 → 23.3) but
worsened two of nine single-sector cases and still used a scalar site id. These historical
facts are documented in `docs/methodology.md` and `AGENTS.md`; they are not re-runs in
this phase. The v2/v3 work fixes the limitations: 9-dim failed mask, QoS-aligned reward,
multi-layout training, detector in the loop and held-out evaluation.

---

## 4. Protocol (train / validation / test and budget)

| Split | Layout seeds | Use |
|---|---|---|
| Train | `42, 101–104, 301–316` (21) | Training and design |
| Validation | `401, 402, 403` | Every development decision (reward, ablation, stress, hybrid) |
| Test | `201, 202, 203` | One final evaluation only |

`assert_no_test_seeds()` is called by every training/sweep entry point on the layout-seed
list. The test layouts were never used for tuning, early stopping or model selection.

**Evaluation-budget definition.** One network evaluation = measuring the KPIs of one
candidate configuration for all nine cells.
- PPO / SAC episode = 5 evaluations; with the initial outage measurement, **6** on the
  budget curve.
- Random search of size N = N evaluations.
- Coordinate descent / simulated annealing = number of candidate configurations measured.
- Hybrid = 6 + extra annealing evaluations; the reported budgets are 26, 51, 96, 206.

**Run-once evidence.** `son.evaluate_final` ran **exactly once** on 201–203 (2026-12-08)
and `--force` was **not** used. `results/tables/final_manifest.json` records
`"force": false`, `"force_reason": null`, and SHA-256 hashes for the five PPO models and
detector v3. No test-layout result in this report comes from a second run.

---

## 5. Methods

### 5.1 Baselines
- **No action:** keep the default configuration on surviving cells.
- **Max power:** 48 dBm on every surviving cell.
- **Greedy tilt:** coordinate descent over the five tilt levels.
- **Random search (N):** N uniform joint tilt/power samples, best-so-far.
- **Simulated annealing (N):** one-cell tilt/power moves with geometric cooling,
  best-so-far. SA-2000 is the strongest classical reference (`final_budget.md`).
- **Coordinate descent:** one cell at a time over tilts then powers (reported on
  validation; it is **not** run at every budget on test, so no test-budget claim is made
  for it).

### 5.2 PPO v3
Discrete action space `MultiDiscrete([5]*9 + [6]*9)` (tilt index 0–20°, power index
34–48 dBm), 83-dimensional observation (failed mask, tilt/power indices, per-cell
QoS/load/mean SINR/mean RSRP, step fraction, base QoS, previous action). Five agent seeds
(42, 101, 202, 303, 404), 500k steps each, MLP [128, 128], `n_steps=1024`,
`batch=256`, `ent_coef=0.01`, linear LR from 3e-4. Reward variant **b** (incremental QoS
gain + final bonus) was selected on validation only. `best-of-5` selects the best of the
five policy steps from the same rollout; that is the fair 5-evaluation protocol plus the
initial measurement (6 points on the budget curve).

### 5.3 Hybrid
Take the PPO best-of-5 configuration as the annealing seed, then run simulated annealing
for `B = 20, 45, 90, 200` extra evaluations (total 26, 51, 96, 206). This uses the learned
policy to start in a good basin and spends remaining budget locally.

### 5.4 Detector v3
Random forest (300 trees) over noisy, partial KPI measurements. Four per-cell classes:
healthy, failed, partial, degraded neighbour. Features include per-layout healthy baselines,
delta/ratio features and rank/median context. Measurement noise is Gaussian ±1.5 dB on
RSRP/SINR with a random 70–100 % UE subset; labels come from the clean KPI so noise cannot
change the ground truth. Split strictly by layout seed (train 21, validation 401–403).

---

## 6. Validation results

### 6.1 Equal-evaluation search curve (`budget_curve_val.md`)

On validation layouts 401–403, at **5 evaluations** random search is the strongest of the
three searches (28.69 % cell / 28.10 % site); SA at 5 is 34.82 / 28.99 and coordinate
descent is 37.59 / 33.72. From ~500 evaluations upward SA dominates: at 2,000 it reaches
**8.98 % cell / 14.69 % site**, versus random **15.79 / 19.03** and coordinate descent
**15.54 / 19.54**. The old "best of 20k random = upper bound" label was wrong and was
removed: SA-2000 beats the 20k random draw (13.84 / 17.11). Consequence: the method to beat
became **SA-2000**, not random-2000.

### 6.2 PPO v3 on validation (`val_sweep_ppo_v3.md`)

| Outage | PPO last | PPO best-of-5 (6 evals) | Mean SINR | P5 SINR | Throughput |
|---|---:|---:|---:|---:|---:|
| cell | 20.93 ± 0.74 | **19.00 ± 0.51** | 11.56 ± 0.24 | 0.26 ± 0.15 | 310.80 ± 6.85 |
| site | 23.27 ± 0.77 | **22.17 ± 0.52** | 7.41 ± 0.09 | −38.59 ± 0.16 | 250.91 ± 7.35 |

Best-of-5 is 8.1 pt better on cell and 3.3 pt better on site than the strongest classical
methods at 10 evaluations (random-10 27.12 % cell; SA-10 25.42 % site). This is the first
configuration in the project that wins the equal-budget comparison on validation.

### 6.3 Hybrid on validation (`budget_curve_hybrid_val.md`)

| Total evaluations | 6 (PPO) | 26 | 51 | 96 | 206 |
|---|---:|---:|---:|---:|---:|
| cell QoS outage % | 19.00 | 16.63 | 15.10 | 12.82 | **10.91** |
| site QoS outage % | 22.17 | 19.59 | 18.54 | 17.17 | **16.12** |

Against SA-2000 (8.98 / 14.69), hybrid-206 is **+1.92 pt cell / +1.43 pt site**
(`phase_s_derived_gaps.csv`). The Phase N target was "within +1.5 pt using ≤200
evaluations": it was **missed on cell by 0.42 pt** (derived) and met on site. Because the
target was set and judged on validation, the test result below does not retroactively
change that judgement.

### 6.4 Detector and closed loop on validation (`detector_v3_val.md`, `closed_loop_v3_val.md`)

Random forest wins on validation with **macro-F1 0.8925**, accuracy 0.9581 (HistGB 0.8863,
ExtraTrees 0.8862). Class F1: healthy 0.985, failed 0.893, partial 0.783, degraded
neighbour 0.909.

At 1.5 dB noise the exact **failed-only** mask is 62.96 % for single-cell scenarios and
100 % for site; the safe **control mask** (failed or partial) is 88.89 % and 100 %. A -20 dB
partial reduction is nearly indistinguishable from a full outage, which is why the
diagnostic failed mask is imperfect (57.41 % at 0 dB, 62.96 % at 1.5 dB, 66.67 % at 3 dB
for single-cell outages). The closed loop consumes the control mask, so the QoS is
unaffected: cell oracle 18.995 vs detected 18.995 (gap 0.00), site 22.171 vs 22.171.

### 6.5 Stress on validation (`stress_val.md`)

Frozen agents, no retraining. In-distribution 19.00 / 22.17. Double-cell outages (all 36
pairs) **18.79 ± 4.92**, no action 35.72. UE 50 % 19.16 / 20.81; UE 75 % 19.11 / 21.37;
start 10°/43 dBm 19.30 / 22.20. Detector noise 0/1.5/3 dB is exactly flat at 19.17 / 21.37
because the control mask does not change for any of the 36 validation combinations. The
worst degradation is +0.31 pt, and every stressor stays 16–20 points better than no action.

### 6.6 Ablation (`ablation_val.md`, Phase Q)

Seven one-factor arms, three seeds, 200k steps, validation only. Reference best-of-5
**18.48 ± 0.31 cell / 20.95 ± 0.44 site**. Continuous actions 18.57 / 20.99 (tie); old
36-dim observation 19.11 / 21.03 (+0.63 / +0.08); reward a 18.77 / 20.90 and reward c
18.76 / 21.07 (within one seed std of b); one training layout 19.40 / 21.07; five layouts
19.26 / 22.01. Best-of-5 helps every arm (−0.34 to −2.34 pt). Reward b is therefore kept as
a **defensible default, not a measured improvement**.

---

## 7. Final test results (layouts 201–203, one run)

### 7.1 Full comparison (`final_comparison.md`)

| Method | Cell QoS % | Site QoS % |
|---|---:|---:|
| no action | 35.62 | 35.22 |
| max power | 34.63 | 33.81 |
| greedy tilt | 28.08 | 29.99 |
| random search, 2000 evals | 14.57 | 18.59 |
| simulated annealing, 2000 evals | **8.27** | **15.29** |
| PPO v3 last step (5 seeds) | 19.22 ± 0.51 | 23.83 ± 0.30 |
| PPO v3 best-of-5 (5 seeds) | 17.02 ± 1.00 | 21.68 ± 0.96 |
| hybrid, 26 evals | 14.81 ± 1.00 | 19.48 ± 0.68 |
| hybrid, 51 evals | 13.20 ± 0.81 | 17.90 ± 0.70 |
| hybrid, 96 evals | 11.39 ± 0.93 | 16.67 ± 0.94 |
| hybrid, 206 evals | 9.66 ± 0.53 | 15.39 ± 0.35 |

### 7.2 Equal-budget table (`final_budget.md`)

| Budget | Random cell | SA cell | Random site | SA site |
|---:|---:|---:|---:|---:|
| 5 | 25.29 | 32.14 | 26.18 | 31.02 |
| 10 | 24.07 | 28.37 | 25.79 | 28.60 |
| 25 | 21.67 | 23.42 | 23.22 | 21.95 |
| 50 | 20.07 | 19.38 | 21.66 | 20.54 |
| 100 | 19.68 | 15.70 | 21.15 | 18.62 |
| 500 | 15.94 | 9.34 | 19.74 | 16.82 |
| 2000 | 14.57 | 8.27 | 18.59 | 15.29 |

PPO best-of-5 is plotted at 6 evaluations: **17.02 cell / 21.68 site**, better than random
and SA at both 5 and 10 evaluations, and better than greedy tilt, max power and no action
from `final_comparison.md`.

### 7.3 Paired bootstrap (`final_bootstrap.md`, 10,000 resamples)

| Comparison | Cell diff (95 % CI) | Site diff (95 % CI) |
|---|---|---|
| PPO best-of-5 − random-2000 | +2.46 (1.68, 3.22) | +3.09 (1.67, 4.66) |
| PPO best-of-5 − SA-2000 | +8.76 (7.22, 10.31) | +6.40 (3.95, 8.39) |
| hybrid-206 − random-2000 | −4.91 (−5.46, −4.34) | −3.21 (−4.34, −2.10) |
| hybrid-206 − SA-2000 | **+1.40 (0.56, 2.20)** | **+0.10 (−1.46, 1.50)** |
| hybrid-26 − random-2000 | +0.24 (−0.35, 0.87) | +0.89 (0.02, 1.98) |

Positive = worse outage. Every PPO-vs-search CI excludes zero in the **unfavourable**
direction. Hybrid-206 beats random-2000 on both outage types, ties SA-2000 on site, and is
significantly worse on cell.

### 7.4 The +1.5 pt target, stated precisely

The target was set and judged on **validation**, where hybrid-206 missed it on cell by
**0.42 pt** (`phase_s_derived_gaps.csv`; raw values in `budget_curve_hybrid_val.md` and
`budget_curve_val.md`). On **test** the point estimates are inside 1.5 pt (cell +1.40,
site +0.10), but this is **not claimed as met**: the target was set on validation and the
cell 95 % CI upper bound is **2.20**. Report both sides; never write "target met".

### 7.5 The "~10× fewer evaluations" claim

206 vs 2,000 is **9.71×** fewer evaluations (`phase_s_derived_gaps.csv`). It is honest only
with scope:
- **Site:** hybrid-206 (15.39) ties SA-2000 (15.29) and beats SA-500 (16.82).
- **Cell:** SA-500 already reaches **9.34**, which is better than hybrid-206's **9.66**.
  So on cell the 10× claim does **not** hold; the hybrid needs more than ~500 evaluations
  to match SA there.

State it as "about 10× fewer on site against SA-2000; on cell SA-500 is already slightly
better than hybrid-206".

---

## 8. Closed loop on test (`final_closed_loop.md`)

Detector v3 at 1.5 dB noise on a fixed 75 % UE subset:

| Outage | Oracle QoS % | Detected QoS % | Gap | Failed-mask exact % | Control-mask exact % |
|---|---:|---:|---:|---:|---:|
| cell | 15.70 ± 1.02 | 15.53 ± 0.96 | **−0.17** | 70.37 | 92.59 |
| site | 20.30 ± 1.37 | 20.30 ± 1.37 | **0.00** | 100.00 | 100.00 |

The correct description is **"no measurable loss"**. The cell sign is measurement noise on
the fixed subset, not evidence that detector errors help; never say "better than the
oracle". The failed-only mask is exact on 70.37 % of cell cases, the safe control mask on
92.59 %; site is exact on both.

---

## 9. Stress tests on test (`final_stress.md`)

Frozen models, no retraining.

| Stress | Setting | Cell QoS % | Site QoS % |
|---|---|---:|---:|
| in-distribution | default | 17.02 | 21.68 |
| double-cell | all 36 pairs | 16.74 | — |
| UE density | 50 % | 13.82 | 21.27 |
| UE density | 75 % | 15.70 | 20.30 |
| start config | 10° / 43 dBm | 17.19 | 21.89 |
| detector noise | 0 / 1.5 / 3 dB | 15.90 | 19.97 |

The detector-noise stress rows differ from the closed-loop detected row (15.53 / 20.30)
because both use the same fixed 75 % UE subset but draw measurement noise from different
RNG streams (stress `default_rng(9000 + 10·noise_db + layout_seed)`, closed loop
`default_rng(31415 + layout_seed)`). Verifying read-only against
`final_stress_raw.csv` and `final_closed_loop.csv`, exactly nine (layout × scenario) units
differ and all are on layout 203 — the only layout where the detector control mask is not
exact; the UE-75 % stress row equals the closed-loop oracle on all 36 units. No stress axis
reverses the ranking, and every row remains 15–20 points better than no action.

---

## 10. Negative results

1. **SAC v3 failed to close the gap.** Five seeds × 150k steps (`train_freq=2`) reached
   **20.60 ± 1.26 cell / 22.51 ± 0.63 site** (`comparison_v3.md`). That beats no action,
   max power and greedy tilt, but is worse than PPO v2 (18.28 / 21.08) and clearly worse
   than random-2000 (14.57 / 18.59). A `train_freq=1` run was not attempted; tuning it on
   the test layouts would violate the protocol.
2. **PPO does not beat long classical search.** On test, PPO best-of-5 is worse than
   random-2000 by +2.46 / +3.09 pt and worse than SA-2000 by +8.76 / +6.40 pt, with CIs
   excluding zero (`final_bootstrap.md`). The defensible claim is "good configuration in
   about 6 evaluations", not "beats 2,000-evaluation search".
3. **Reward choice did not replicate.** The single-seed 200k ordering that selected reward
   b was not reproduced at three seeds; a/b/c are within noise (`ablation_val.md`). Reward b
   stays as a default, not a measured win.

---

## 11. Limitations

- **Detector diagnostic accuracy.** The failed-only mask is exact on 70.37 % of test cell
  cases. A −20 dB partial fault is nearly indistinguishable from a full outage, and a
  false alarm on a healthy cell is the error direction to watch. The control mask is safer
  (92.59 % cell, 100 % site) but is not perfect.
- **Noise axis is flat by construction.** The control mask did not change at 0/1.5/3 dB for
  any validation or test combination, so the stress result measures mask stability, not
  graceful degradation of the detector.
- **Discrete tilt grid.** Only 0/5/10/15/20° and 34–48 dBm are available.
- **Evaluation budget.** Hybrid-206 beats random but not SA on cell; SA-500 is already
  better on cell.
- **Statistical scope.** The bootstrap resamples 27 cell / 9 site units after averaging
  over agent seeds; it describes scenario uncertainty, not training-seed variance.
- **Historical v1 numbers** come from `docs/methodology.md` / `AGENTS.md`, not from a
  Phase S re-run.

---

## 12. Reproducibility

- Windows PowerShell + `.venv` Python 3.12; `pytest -q` → **65 passed** (2026-12-08).
- `scripts/run_all.ps1` reproduces tables/figures and **skips finished artifacts**.
  It never invokes `son.evaluate_final`; it prints "Phase R already executed; see
  final_manifest.json".
- Frozen artifacts and hashes: `results/tables/final_manifest.json`. Models and test
  layouts were not modified in Phase S.
- Key tables: `final_comparison.md`, `final_budget.md`, `final_hybrid.md`,
  `final_bootstrap.md`, `final_closed_loop.md`, `final_stress.md`,
  `final_ppo.md`, `final_baselines.md`; validation: `budget_curve_val.md`,
  `val_sweep_ppo_v3.md`, `budget_curve_hybrid_val.md`, `detector_v3_val.md`,
  `closed_loop_v3_val.md`, `stress_val.md`, `ablation_val.md`.
- Derived arithmetic: `results/tables/phase_s_derived_gaps.csv`.
- Figures: `results/figures/final_comparison.png`, `final_budget.png`,
  `final_closed_loop.png`, `final_stress.png`, `budget_curve_val_v3.png`,
  `learning_curve_ppo_v3.png`, `before_after_bars_v3.png`, `ablation.png`,
  `detector_v3_confusion_matrix.png`, `stress_val.png`, `demo_Site0_Sec1.png`.
