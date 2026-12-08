# 5G Self-Healing SON with Reinforcement Learning (v3)

A closed-loop outage-compensation controller for a 3-site × 3-sector 5G network. A random
forest **fault detector** turns measured KPIs into a per-cell control mask, a **PPO** agent
chooses transmit power and antenna tilt for the surviving cells, and an optional
**simulated-annealing** refinement trades extra evaluations for lower outage. The models are
trained on ray-traced Sionna channel gain banks (3.5 GHz, 20 MHz) and evaluated with a
strict train / validation / test protocol.

**Honest headline.** PPO produces a good configuration in **about 6 network evaluations**
(17.02 % cell / 21.68 % site QoS outage on the frozen test layouts). It **does not** beat a
2,000-evaluation classical search: random-2000 reaches 14.57 / 18.59 and simulated
annealing-2000 reaches 8.27 / 15.29, and the paired bootstrap excludes zero in the
unfavourable direction. A hybrid at **206 evaluations** reaches 9.66 / 15.39 — statistically
tied with SA-2000 on site, but **1.40 pt worse on cell** (95 % CI 0.56 to 2.20).

---

## Architecture

```mermaid
flowchart LR
    A["Outage occurs<br/>cell / site / partial / double"] --> B["KPI measurement<br/>RSRP, SINR, load, throughput"]
    B --> C["Fault detector v3<br/>random forest, 4 per-cell classes"]
    C -->|"9-cell control mask<br/>(failed or partial)"| D["PPO v3 policy<br/>5 tilts × 6 powers per cell"]
    D --> E["Best-of-5 selection<br/>(6 network evaluations)"]
    E --> F{"Extra budget?"}
    F -->|"yes"| G["Simulated annealing<br/>from the PPO configuration"]
    F -->|"no"| H["Apply configuration"]
    G --> H
    H --> I["Measure QoS, SINR, throughput"]
    I --> B
```

The production path is detector → control mask → PPO → best-of-5. The hybrid path adds a
short annealing phase (total budgets 26, 51, 96, 206 evaluations).

---

## Final test results (layouts 201–203, evaluated once)

Copied from `results/tables/final_comparison.md`. QoS outage % (lower is better); PPO and
hybrid rows are mean ± std over five agent seeds, deterministic baselines over the 27 cell
/ 9 site units.

| Method | Cell | Site |
|---|---:|---:|
| no action | 35.62 | 35.22 |
| max power | 34.63 | 33.81 |
| greedy tilt | 28.08 | 29.99 |
| random search, 2000 evals | 14.57 | 18.59 |
| simulated annealing, 2000 evals | **8.27** | **15.29** |
| PPO v3 last step | 19.22 ± 0.51 | 23.83 ± 0.30 |
| PPO v3 best-of-5 | 17.02 ± 1.00 | 21.68 ± 0.96 |
| hybrid, 26 evals | 14.81 ± 1.00 | 19.48 ± 0.68 |
| hybrid, 51 evals | 13.20 ± 0.81 | 17.90 ± 0.70 |
| hybrid, 96 evals | 11.39 ± 0.93 | 16.67 ± 0.94 |
| hybrid, 206 evals | 9.66 ± 0.53 | 15.39 ± 0.35 |

Paired bootstrap (10,000 resamples, `results/tables/final_bootstrap.md`):
- PPO best-of-5 is **worse** than random-2000 by +2.46 pt cell (CI 1.68–3.22) and +3.09 pt
  site (1.67–4.66), and worse than SA-2000 by +8.76 / +6.40.
- Hybrid-206 beats random-2000 by −4.91 / −3.21, ties SA-2000 on site (+0.10, CI −1.46 to
  1.50), and is +1.40 pt worse on cell (CI 0.56–2.20).
- At 26 evaluations the hybrid ties random-2000 on cell (+0.24, CI −0.35 to 0.87) and is
  slightly worse on site (+0.89, CI 0.02 to 1.98).

**The +1.5 pt target.** It was set and judged on **validation**, where the hybrid missed it
on cell by 0.42 pt. On test the point estimates are inside 1.5 (cell +1.40, site +0.10),
but it is **not claimed as met**: the target was set on validation and the cell CI upper
bound is 2.20.

**"~10× fewer evaluations".** 206 vs 2,000 is 9.71×. It holds on site against SA-2000
(hybrid 15.39 vs 15.29) but not on cell: SA-500 already reaches 9.34, slightly better than
hybrid-206's 9.66.

---

## Closed loop (detector v3 → PPO v3, test)

From `results/tables/final_closed_loop.md`, at 1.5 dB measurement noise on a fixed 75 % UE
subset:

| Outage | Oracle QoS % | Detected QoS % | Gap | Control-mask exact % |
|---|---:|---:|---:|---:|
| cell | 15.70 ± 1.02 | 15.53 ± 0.96 | −0.17 | 92.59 |
| site | 20.30 ± 1.37 | 20.30 ± 1.37 | 0.00 | 100.00 |

This is **no measurable loss**, not an improvement over the oracle (the sign is noise). The
diagnostic failed-only mask is exact on 70.37 % of test cell cases; the safe control mask
(failed or partial) is exact on 92.59 %.

Stress tests of the frozen agents (`results/tables/final_stress.md`): double-cell 16.74;
UE 50 % 13.82 / 21.27; UE 75 % 15.70 / 20.30; start 10° / 43 dBm 17.19 / 21.89; detector
noise 0/1.5/3 dB flat at 15.90 / 19.97. Every stress row stays 15–20 points better than no
action.

---

## Key figures

- Budget curve on validation: [`budget_curve_val_v3.png`](results/figures/budget_curve_val_v3.png)
- PPO v3 learning curve: [`learning_curve_ppo_v3.png`](results/figures/learning_curve_ppo_v3.png)
- Before/after compensation: [`before_after_bars_v3.png`](results/figures/before_after_bars_v3.png)
- Detector confusion matrix: [`detector_v3_confusion_matrix.png`](results/figures/detector_v3_confusion_matrix.png)
- Final head-to-head: [`final_comparison.png`](results/figures/final_comparison.png)
- Final budget / hybrid: [`final_budget.png`](results/figures/final_budget.png)
- Closed loop on test: [`final_closed_loop.png`](results/figures/final_closed_loop.png)
- Stress tests: [`final_stress.png`](results/figures/final_stress.png)
- Ablation: [`ablation.png`](results/figures/ablation.png)
- Single-scenario demo: [`demo_Site0_Sec1.png`](results/figures/demo_Site0_Sec1.png)

---

## Reproduce on Windows (PowerShell)

```powershell
# 1. Create and activate Python 3.12 virtual environment
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install CPU PyTorch first, then project dependencies
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e . --no-deps

# 3. Run the test suite
.\.venv\Scripts\python.exe -m pytest -q

# 4. Reproduce tables/figures (skips finished artifacts unless -Force)
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1

# 5. Optional: SAC v3 sweep, Phase Q ablation
powershell -ExecutionPolicy Bypass -File scripts\run_sac_v3.ps1
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1 -IncludeAblation
```

`scripts\run_all.ps1` **never** invokes `son.evaluate_final`; it prints
"Phase R already executed; see final_manifest.json" instead. The final test run is frozen
and must not be repeated.

Generate a single-scenario closed-loop demo:

```powershell
.\.venv\Scripts\python.exe -m son.closed_loop --fail Site0_Sec1 --out results\figures\demo_Site0_Sec1.png
```

---

## Repository layout

```
RL-SON/
├─ AGENTS.md / STATUS.md          # project instructions and progress ledger
├─ README.md                      # this file
├─ docs/                          # REPORT.md, VIVA_QA.md, presentation_outline.md,
│                                 # methodology.md, protocol.md, reward.md, results.md
├─ src/son/                       # config, kpi, gain_bank, envs, detector_v3,
│                                 # train_v3, evaluate_final, closed_loop_v3, stress_v3, ...
├─ scripts/                       # run_all.ps1 and training/evaluation wrappers
├─ data/                          # frozen gain banks (train 21, val 3, test 3)
├─ models/                        # frozen detector v3 and PPO v3 checkpoints
├─ results/tables/                # every table as .csv + .md (incl. final_*)
├─ results/figures/               # every plot as PNG
├─ results/runs/                  # run logs, incl. phase_r_final.txt
├─ notebooks/                     # thin read-only presentation notebook
├─ archive/original_notebooks/    # untouched v1 originals
└─ tests/                         # pytest suite (65 tests)
```

---

## Limitations

1. **PPO does not beat long classical search.** At 2,000 evaluations, random and simulated
   annealing are better; the CIs exclude zero. The claim is "good configuration in ~6
   evaluations", not "state of the art".
2. **Hybrid cell gap.** Hybrid-206 is 1.40 pt worse than SA-2000 on cell; SA-500 is already
   better. The ~10× claim holds on site, not on cell.
3. **Detector limits.** Failed-only mask exact on 70.37 % of test cell cases; -20 dB partial
   faults are nearly indistinguishable from full outages. The control mask (92.59 % cell,
   100 % site) is safer but not perfect.
4. **Flat noise axis.** The control mask does not change at 0/1.5/3 dB, so that stress axis
   measures mask stability, not graceful degradation.
5. **Discrete grid.** Tilts are limited to 0/5/10/15/20° and powers to 34–48 dBm.
6. **Historical v1 numbers** (e.g. the first 31 % → 31 % attempt) are documented in
   `docs/methodology.md` and `AGENTS.md`; they were not re-run in this phase.



sha3rawy & Ezzat
Full report: [`docs/REPORT.md`](docs/REPORT.md). Viva preparation:
[`docs/VIVA_QA.md`](docs/VIVA_QA.md). Slides:
[`docs/presentation_outline.md`](docs/presentation_outline.md).
