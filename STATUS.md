# STATUS

## Current owner / last agent: OpenCode-DeepSeek, 2026-12-08 17:40

## NEXT ACTION
Phase S: write `docs/REPORT.md` (problem, architecture, honest scenario history, protocol, methods, validation + final-test results, ablation, stress, detector limitations), `docs/VIVA_QA.md` (20–30 questions), `docs/presentation_outline.md` (12–15 slides naming figure/table files), rebuild `README.md`, extend `scripts/run_all.ps1`, run `pytest -q`, update STATUS (all phases DONE) and tag `v3-final`. Every number must be copied from `results/tables/*.md`, never typed by hand where a table exists.

## Phase N plan (3 lines, written before coding)
1. `src/son/envs_v3.py`: `MultiDiscrete([5]*9+[6]*9)` actions, 83-dim rich observation, reward variants a/b/c, best-of-episode tracking; `tests/test_env_v3.py` uses `check_env`.
2. Train on 21 train layouts with PPO (`DummyVecEnv`, 8 envs, n_steps=1024, batch 256, ent 0.01, linear LR 3e-4); select reward on validation 401–403 only.
3. Evaluate last-step vs best-of-5, then hybrid (PPO best-of-5 warm start + simulated annealing, totals 26/51/96/206 evaluations) on validation; write `val_sweep_*.csv`, `budget_curve_hybrid_val.csv`, figures.

## Phase Q plan (3 lines, written before coding)
1. Extend `SonCompensationEnvV3` with `action_mode=discrete|continuous` and `obs_mode=rich|v2` so every arm changes exactly one factor; keep reward a/b/c as-is.
2. Train 7 arms x 3 seeds (42, 101, 202) x 200k steps on CPU, 5 parallel processes x 2 threads: reference (discrete/rich/b/21 layouts), continuous actions, old 36-dim obs, reward a, reward c, 1 layout, 5 layouts.
3. Evaluate only validation layouts 401-403, report last-step vs best-of-5 (paired, no retraining), write `results/tables/ablation_val.csv`, `results/figures/ablation.png`, interpretation in `docs/results.md`. BC arm is optional and only if time allows.

## Phase Q timing decision
One reference 200k run measured at **14.8 min** (2 threads, 21 layouts). 21 runs at 5 parallel processes ≈ 60-75 min, so the planned 3 seeds x 200k fits without reducing steps or seeds. No change to the requested budget.

## Phase table
| Phase | Status | Artifact paths | Key numbers / notes |
|---|---|---|---|
| Baseline (v1) | DONE | `archive/original_notebooks/*`, `data/son_dataset.csv`, `data/gain_bank_clean.npz`, `models/fault_detector.pkl`, `models/ppo_son_agent.zip` | Detector v1 RF+delta macro-F1 0.881; PPO v1 QoS outage: Site0 14.0%, Site1 15.1%, Site2 23.3% (86 static UEs) |
| A | DONE | `.gitignore`, `requirements.txt`, `STATUS.md`, `src/son/__init__.py`, `data/`, `models/`, `archive/original_notebooks/` | Repo skeleton created, originals moved intact, git initialized |
| B | DONE | `pyproject.toml`, `src/son/config.py`, `src/son/kpi.py`, `src/son/gain_bank.py`, `tests/test_kpi.py` | `pytest -q`: 7 passed; reproduces v1 QoS outage (29.1->14.0, 27.9->15.1, 40.7->23.3) and Site2 TP 158.4 Mbps |
| C | DONE | `colab/hello_gpu.py`, `docs/colab_manual.md` | `google-colab-cli==0.8.1` works natively on Windows (`colab run --gpu T4 colab\hello_gpu.py` -> `DONE hello_gpu`) |
| D | DONE | `data/gain_bank_seed*.npz`, `colab/build_gain_banks.py` | 8 gain banks generated on Colab T4 (83–95 outdoor UEs each; train: 42, 101–104; test: 201–203) |
| E | DONE | `src/son/envs.py`, `docs/reward.md`, `tests/test_env.py` | `SonCompensationEnv` (36-dim obs w/ 9-dim failed mask, QoS+SINR+TP reward, multi-layout) passes `check_env` (`10 passed`) |
| F | DONE | `src/son/baselines.py`, `results/tables/baselines.csv`, `results/tables/baselines.md` | Held-out (201–203) QoS outage: cell no_action 35.62% / greedy 28.08% / random2000 14.57%; site no_action 35.22% / greedy 29.99% / random2000 18.59% |
| G | DONE | `src/son/train_ppo.py`, `src/son/evaluate.py`, `models/ppo_v2_seed*.zip`, `results/tables/comparison_heldout.csv`, `results/figures/learning_curve_ppo_v2.png`, `results/figures/before_after_bars.png` | 5 seeds (60k steps each); held-out cell QoS 18.28±1.14% (v1: 29.51%, greedy: 28.08%, random2k: 14.57%); site QoS 21.08±0.48%, TP 246.13±8.79 Mbps |
| H | DONE | `src/son/detector.py`, `src/son/closed_loop.py`, `data/son_dataset_v2.csv`, `models/fault_detector_v2.pkl`, `results/tables/detector_v2_report.csv`, `results/tables/closed_loop_heldout.csv`, `results/figures/detector_v2_confusion_matrix.png`, `results/figures/demo_Site0_Sec1.png` | Detector v2 held-out Macro-F1 0.816 (Failed F1 0.988); Closed-loop Mask Exact Match 100.0% on held-out cell & site outages |
| I | DONE | `README.md`, `docs/methodology.md`, `docs/results.md`, `scripts/run_all.ps1`, `tests/test_closed_loop.py` | All docs, tables, figures, and reproducible `run_all.ps1` script finalized; `pytest -q` passes |
| Presentation | DONE | `notebooks/01_Closed_Loop_Presentation.ipynb`, `tests/test_presentation_assets.py` | Thin read-only notebook (14 cells): imports `src/son`, loads `fault_detector_v2.pkl` + `ppo_v2_seed42.zip`, displays held-out tables/figures; no Drive mount or in-notebook pip install |
| J (optional SAC v3) | DONE | `src/son/train_sac.py`, `src/son/evaluate_v3.py`, `scripts/train_sac_all.py`, `scripts/run_sac_v3.ps1`, `models/sac_v3_seed*.zip`, `results/tables/comparison_v3.csv/.md`, `results/figures/before_after_bars_v3.png`, `results/figures/learning_curve_sac_v3.png` | 5 seeds × 150k SAC steps; held-out QoS 20.60±1.26% cell / 22.51±0.63% site; did NOT beat `random_search` (14.57%/18.59%) or PPO v2 (18.28%/21.08%); beats `no_action`/`max_power`/`greedy_tilt` |
| K | DONE (branch `phase-k-improvements`) | `docs/protocol.md`, `src/son/config.py`, `tests/test_protocol.py` | Protocol fixed: train `42,101–104,301–316` (21 layouts), validation `401–403`, test `201–203` final-only. `assert_no_test_seeds` guard called by `train_ppo`, `train_sac`, and the SAC sweep; `pytest -q` 20 passed |
| L | IN_PROGRESS | `data/gain_bank_seed301–316.npz`, `data/gain_bank_seed401–403.npz`, `results/tables/gain_bank_inventory.csv` | Colab T4 built all 19 layouts (84–96 outdoor UEs each); files downloading, then `scripts/validate_gain_banks.py` writes the inventory |
| M | DONE | `src/son/baselines.py` (budget functions), `src/son/evaluate_budget.py`, `tests/test_budget.py`, `results/tables/budget_curve_val.csv`/`.md`, `results/figures/budget_curve_val.png` | Val layouts 401–403, best-so-far at 5/10/25/50/100/500/2k/20k evaluations. At 2k: SA 8.98% cell / 14.69% site, random 15.79/19.03, CD 15.54/19.54. At 5 evals random wins (28.69/28.10). SA at 2k beats the 20k random reference (13.67/16.86) → that reference is not an upper bound |
| N | DONE | `src/son/envs_v3.py`, `src/son/train_v3.py`, `src/son/evaluate_v3_rl.py`, `src/son/hybrid_v3.py`, `models/ppo_v3_seed*.zip`, `results/tables/val_sweep_ppo_v3.csv`/`.md`, `results/tables/val_sweep_reward*.csv`, `results/tables/budget_curve_hybrid_val.csv`/`.md`, `results/figures/learning_curve_ppo_v3.png`, `results/figures/budget_curve_val_v3.png` | Reward b selected on val (200k, 1 seed). 5 seeds × 500k, best-of-5 at 6 evals: **19.00 ± 0.51% cell / 22.17 ± 0.52% site**; last-step 20.93 / 23.27. Beats every classical method at ≤10 evals (random-10 27.12/27.33, SA-10 31.59/25.42, CD-10 36.19/32.82). Hybrid at 206 evals: 10.91/16.12 vs SA-2000 8.98/14.69 (gap +1.92/+1.43, target met on site, missed by 0.42 pt on cell) |
| O | DONE | `src/son/detector_v3.py`, `src/son/closed_loop_v3.py`, `data/son_dataset_v3.csv`, `models/fault_detector_v3.pkl`, `results/tables/detector_v3_val.csv`/`.md`, `results/tables/detector_v3_mask_match_val.csv`/`.md`, `results/tables/closed_loop_v3_val.csv`/`.md`, `results/figures/detector_v3_confusion_matrix.png`, `tests/test_detector_v3.py` | 5 fault types, ±1.5 dB noise, 70–100% UE subsets, context features; RF wins val macro-F1 **0.8925** (HistGB 0.8863, ET 0.8862), accuracy 0.9581. Control-mask exact (failed|partial): 89–100% for faults; failed-mask single-cell 57–67% because -20 dB partial is indistinguishable. Closed loop (noise 1.5) QoS gap oracle vs detected **0.00 cell / 0.00 site** (strict failed mask +0.02 cell) |
| P | DONE | `src/son/stress_v3.py`, `tests/test_stress_v3.py`, `results/tables/stress_val.csv`/`.md`, `results/tables/stress_val_raw.csv`, `results/figures/stress_val.png` | Frozen 5 PPO v3 agents, no retraining. In-distribution 19.00/22.17. Double-cell (all 36 pairs): **18.79 ± 4.92 cell-like** (no action 35.72, max power 32.79). UE 50%: 19.16/20.81; UE 75%: 19.11/21.37; start 10°/43 dBm: 19.30/22.20; detector noise 0/1.5/3 dB (75% UEs): 19.17/21.37 identical — control mask verified noise-invariant for all 36 val combinations. Worst degradation +0.31 pt |
| Q | DONE | `src/son/ablation.py`, `scripts/run_ablation.py`, `tests/test_ablation.py`, `models/ppo_v3_ablation/*.zip` (21), `results/tables/ablation_val.csv`/`.md`, `results/tables/ablation_val_raw.csv`, `results/tables/ablation_best_of_5_delta.csv`, `results/figures/ablation.png`, `docs/results.md` §9 | 7 arms x 3 seeds (42,101,202) x 200k steps, validation 401-403 only. Reference best-of-5 **18.48 ± 0.31 cell / 20.95 ± 0.44 site**. Continuous 18.57/20.99 (≈tie); old 36-dim obs 19.11/21.03 (+0.63/+0.08); reward a 18.77/20.90, c 18.76/21.07 (all within noise); 1 layout 19.40/21.07, 5 layouts 19.26/22.01; best-of-5 helps every arm (−0.34 to −2.34 pt) |
| R | DONE | `src/son/evaluate_final.py`, `tests/test_final.py`, `results/tables/final_baselines.csv/.md`, `final_ppo.csv/.md` + `final_ppo_raw.csv`, `final_budget.csv/.md`, `final_hybrid.csv/.md`, `final_closed_loop.csv/.md`, `final_stress.csv/.md` + `final_stress_raw.csv`, `final_bootstrap.csv/.md`, `final_comparison.csv/.md`, `final_manifest.json`, `results/figures/final_*.png`, `results/runs/phase_r_final.txt`, `docs/results.md` §10 | Run once on 201–203. PPO best-of-5 **17.02 ± 1.00 cell / 21.68 ± 0.96 site**; SA-2000 **8.27 / 15.29**, random-2000 14.57 / 18.59. Bootstrap vs random-2000: PPO **+2.46 / +3.09 pt worse** (both CI exclude 0); vs SA-2000 +8.76 / +6.40 worse. Hybrid@206 **9.66 ± 0.53 / 15.39 ± 0.35**: better than random (−4.91 / −3.21), +1.40 cell worse than SA (CI 0.56–2.20) and site tie (+0.10, CI −1.46–1.50). Hybrid@26 ties random cell (+0.24, CI −0.35–0.87). Closed loop gap −0.17 cell / 0.00 site; control mask exact 92.6% cell, 100% site. Double 16.74, UE50 13.82/21.27, UE75 15.70/20.30, start 17.19/21.89, noise flat 15.90/19.97 |
| S | TODO | `docs/REPORT.md`, `docs/VIVA_QA.md`, `docs/presentation_outline.md`, `README.md` | Report, viva Q&A, slides, final README, tag `v3-final` |

## In-progress marker
None. Phases Q and R are complete. The Phase R test evaluation was executed **exactly once** on 2026-12-08; log `results/runs/phase_r_final.txt`, manifest `results/tables/final_manifest.json` (model + detector SHA-256). No rerun is planned.

## Decisions
1. Repo root is `C:\Users\Ezzat-PC\Desktop\Project` (files moved from `drive-download-20261207T132835Z-1-001/` into `data/`, `models/`, and `archive/original_notebooks/`).
2. `demo_dashboard_Site0.png` and `demo_dashboard_Site1.png` were moved to `archive/original_notebooks/` as original v1 artifacts.
3. Created `.venv` with native Windows Python 3.12 (`py -3.12 -m venv .venv`) instead of MSYS2 Python so prebuilt CPU PyTorch and scientific wheels install cleanly.
4. Installed `google-colab-cli==0.8.1` via `uv tool install google-colab-cli`; OAuth succeeded and `colab run --gpu T4` works natively on Windows.
5. `SonCompensationEnv` uses 36-dim normalized observations (`failed_mask(9)`, `tilts_norm(9)`, `powers_norm(9)`, `cell_qos_ratios(9)`) and a reward combining QoS outage reduction (1.5x), mean SINR gain (0.3x), throughput gain (0.1x), and excess power penalty (0.05x).
6. Detector v2 (`son_dataset_v2.csv`, 2880 rows) is split strictly by UE-layout seed (train: 42, 101–104; test: 201–203) to avoid layout leakage.
7. The presentation notebook is read-only and deliberately thin: it bootstraps `src/` onto `sys.path`, loads `models/fault_detector_v2.pkl` + `models/ppo_v2_seed42.zip`, calls `son.closed_loop.run_closed_loop_episode`, and displays existing files from `results/`; no KPI/env logic is copied into the notebook.
8. SAC v3 uses `stable_baselines3.SAC` with MLP `[128,128]`, `lr=3e-4`, `buffer_size=300k`, `learning_starts=5k`, `batch_size=128`, `tau=0.005`, `gamma=0.99`, `train_freq=2`, `gradient_steps=1`, automatic entropy tuning, 150k steps per seed, CPU. `train_freq=2` was chosen to keep the 5-seed sweep practical on the user's laptop; this is documented as a limitation rather than tuned on test layouts.
9. SAC v3 evaluation reuses the PPO v2 rollout helper (`_eval_ppo_v2_on_scenario`) and the exact held-out layouts/scenarios 201–203. `comparison_v3.csv` keeps the validated v2 rows unchanged and appends SAC rows; it is a new versioned artifact, not an overwrite.
10. Phase K fixes the protocol: train layouts `42,101–104,301–316` (21), validation `401–403` (3), test `201–203` (3, final evaluation only). `assert_no_test_seeds` is called on **layout** seed lists, not agent seeds, because agent seed `202` is legitimate and is not a layout seed.
11. Evaluation budget definition (used in Phases M/R): one network evaluation = one candidate tilt/power configuration for all 9 cells. A PPO/SAC episode is 5 evaluations; random search of size N is N; hybrid is 5 + extra search evaluations. Latency is reported separately.
12. Phase L: `colab/build_gain_banks.py` gained `--seeds` / `--out-dir` with the old default seed list unchanged. New layouts use the unchanged scene, tower positions/heights and tilt levels; only UE positions differ. Result: 84–96 outdoor UEs per layout (seeds 301–316, 401–403).
13. Phase M: the 20k-budget curve is CPU-heavy (~28 min per layout), so `src/son/evaluate_budget.py --jobs 3` runs one process per validation layout. Reporting is **best-so-far**: after `b` evaluations each method keeps its best measured configuration, so early-converging searches (coordinate descent) carry their final value forward; `--refill` re-applies this to an existing CSV.
14. Phase M changed the reference baseline: simulated annealing at 2,000 evaluations (8.98% cell / 14.69% site on val) is the method to beat, not `random_search(2000)` (15.79/19.03). The old "best of 20k = upper bound" label was removed because SA at 2k beats the 20k random draw.
15. Phase N action space is `MultiDiscrete([5]*9 + [6]*9)` (tilt index 0–20°, power index 34–48 dBm) and the observation is 83-dim. Reward variant b (incremental QoS gain + final bonus) was chosen on validation because it had the best cell QoS at 200k (18.39 vs 19.58 a / 19.41 c) while tying on site; it is not tuned on 201–203.
16. The 5-seed PPO v3 run was parallelised as 5 processes × 2 threads (`scripts/train_v3_all.py --threads 2`) on the laptop CPU. Wall time ≈ 33 min for 5 × 500k steps including validation and hybrid. Models are frozen after this run.
17. Phase O uses two mask semantics: `mask_exact` is the diagnostic failed-cell mask; `control_exact` is the safe control mask (failed **or** partial). The closed loop consumes the control mask. Reporting both avoids hiding diagnostic errors behind the safe action.
18. Phase O labels are computed from the clean KPI while features come from the noisy measurement (Gaussian ±1.5 dB on RSRP/SINR, random 70–100% UE subset). Validation is strictly layouts 401–403; `201–203` are untouched and reserved for `son.evaluate_final.py` (Phase R).
19. Phase P fixes one UE subset per (layout, density) with seed `5000 + layout + percent`, and passes the indices into the env (`ue_indices` option), so PPO and the baselines see exactly the same users. This avoids confounding method differences with random subset draws.
20. Phase P uses the nearest available tilt to the requested 8°: tilt levels are 0/5/10/15/20°, so 8° becomes **10°**; the only real change in that axis is 40 → 43 dBm. Documented rather than silently rounding.
21. Phase P detector-noise rows use the 75% UE subset because the full-86-UE control mask is completely noise-invariant (verified) and the subset matches the detector's training condition. The flat 0/1.5/3 dB result is reported as measured.
22. Phase Q uses 200k steps for every arm (including the reference), not the 500k of the frozen Phase N agents. This keeps the 21-run sweep at ~65 min; cross-budget comparisons to Phase N are explicitly avoided in `docs/results.md` §9.
23. Phase Q omitted the optional behaviour-cloning warm-start arm, as instructed, because the 7 planned one-factor arms already completed. The best-of-5 axis is a paired comparison from the same rollout and needs no retraining.
24. Phase Q keeps the full 21-layout set as the reference after the layout arms confirmed it is the best site-outage configuration; no model was retrained or replaced on the basis of the test layouts (untouched).
25. Phase R dry run (`--dry-run`, validation layouts 401-403, budgets 20/20, hybrid 8/11, bootstrap 200): all code paths wrote `results/runs/20261208_170646_dry_run_phase_r/`. The produced `dryrun_ppo_raw.csv` and `dryrun_stress_raw.csv` are byte-identical (SHA256) to the existing `val_sweep_ppo_v3.csv` and `stress_val_raw.csv`, which confirms the frozen-model, scenario, UE-subset and stress logic. No 201-203 data was read by the dry run.
26. Phase R final run: executed once with `python -m son.evaluate_final` at 2026-12-08, logged to `results/runs/phase_r_final.txt`; outputs `final_*` in `results/tables/` and `results/figures/`. Budgets: random/SA 2000 evaluations, hybrid 26/51/96/206, closed loop 1.5 dB noise on a fixed 75% UE subset, 10,000 paired bootstrap resamples. Models were frozen and unchanged (`git status models/` clean; hashes in `final_manifest.json`). Nothing was tuned or selected from these numbers.
27. Phase R comparison convention: PPO/hybrid rows are mean ± std over the 5 agent seeds (each seed first averaged over all layout x scenario units); deterministic baselines are mean ± std over the 27 cell / 9 site units. The paired bootstrap resamples the 36 (layout x scenario) units after averaging PPO over seeds, so its CI describes scenario uncertainty, not training-seed variance.

## Known issues / failed attempts
- `colab new -s son --gpu T4` hung/timed out when piped; `colab run --gpu T4 --keep --timeout 0 -s son <script>` works reliably. Also, an existing unmanaged Colab T4 session must be stopped (`colab stop -s <id>`) before allocating a new free-tier T4.
- `random_search` (2000 samples per outage) still achieves lower QoS outage than PPO v2 (14.57% vs 18.28% on cell; 18.59% vs 21.08% on site), though PPO v2 achieves higher Mean SINR on cell outages (12.15 vs 10.66 dB), higher throughput on site outages (246.13 vs 240.42 Mbps), and single-pass decision inference in milliseconds. Reported honestly in `docs/results.md` and `README.md`.
- Phase M refined the previous point: the 2000-vs-5 comparison was a budget mismatch. On validation layouts, simulated annealing at 2,000 evaluations beats `random_search(2000)` (8.98% vs 15.79% cell, 14.69% vs 19.03% site), and at 5 evaluations random search beats both SA and coordinate descent. This is documented in `docs/results.md` §5 and `docs/methodology.md` §4.
- SAC v3 (5 seeds × 150k steps per seed, `train_freq=2`) is a negative result: 20.60 ± 1.26% cell / 22.51 ± 0.63% site QoS outage, i.e. better than `no_action`/`max_power`/`greedy_tilt` but behind PPO v2 (18.28/21.08) and clearly behind `random_search` (14.57/18.59). A `train_freq=1` SAC run was not attempted because it roughly doubles CPU time; do not tune this on layouts 201–203.
- `nbformat`/`nbconvert` are not installed in `.venv`; the presentation notebook was validated by JSON parsing plus executing all code cells with a stubbed `IPython.display`. It needs a Jupyter/VS Code kernel to render interactively.
- Phase L blocker (resolved 2026-12-07): `data/gain_bank_seed301–316.npz` and `401–403.npz` did not exist before this session; all 19 were built on Colab and validated.
- PPO v3 target check (Phase N): best-of-5 beats every classical method at ≤10 evaluations on validation. It does **not** beat SA-2000 with 6 evaluations (19.00/22.17 vs 8.98/14.69) — that was never the target. Hybrid at 206 evaluations is +1.92 pt cell / +1.43 pt site from SA-2000; the cell gap misses the +1.5 pt goal by 0.42 pt.
- Detector v3: `-20 dB` partial faults are nearly indistinguishable from full outages, so single-cell failed-mask exact match is 57–67%. The safe control mask (failed|partial) recovers 89–94% and the closed-loop QoS gap is 0.00 pt; this limitation is documented in `docs/results.md` §7, not hidden.
- `models/fault_detector_v3.pkl` is ~33 MB (300-tree RF). If repo size becomes a problem, switch to HistGB (0.8863 macro-F1, ~1 MB) — do not silently swap it.
- Phase P: the detector-noise axis is exactly flat (0/1.5/3 dB give identical QoS) because the closed-loop control mask does not change at any of the 36 validation combinations. This is a genuine robustness result, not a caching bug; the diagnostic 4-class labels still change with noise (section 7 mask-match table).
- Phase P: double-cell outages are not harder than single-cell for this agent (18.79 vs 19.00), so a `ppo_v3b` retrain with 20% double outages is **not** needed. Do not add one without new evidence.
- Phase Q: at 3 seeds x 200k steps, reward variants a (18.77/20.90) and c (18.76/21.07) are within one seed std of b (18.48/20.95). The earlier single-seed 200k ordering that selected b is therefore not reproduced; this is reported in `docs/results.md` §9 and b is kept as a defensible default, not claimed as a measured improvement. No retraining was done.
- Phase Q: continuous actions tie discrete actions at best-of-5 (18.57/20.99 vs 18.48/20.95), so the action space is not the bottleneck. The old 36-dim observation is the only arm with a clearly worse last-step cell result (21.46 vs 19.48). Do not re-open the observation design without a new hypothesis.
- Phase R (honest result): PPO v3 best-of-5 does **not** beat the 2,000-evaluation classical searches on the test layouts: 17.02/21.68 vs random-2000 14.57/18.59 and SA-2000 8.27/15.29. The paired bootstrap excludes zero in the unfavourable direction (+2.46/+3.09 pt vs random, +8.76/+6.40 vs SA). This is reported as measured in `docs/results.md` §10 and must not be spun as a win. The defensible claim remains "good configuration in about 6 network evaluations", and the hybrid at 206 evaluations is competitive with SA-2000 on site but 1.40 pt worse on cell.
- Phase R: at 26 evaluations the hybrid is statistically tied with random-2000 on cell (+0.24 pt, CI −0.35 to 0.87) and slightly worse on site (+0.89, CI 0.02 to 1.98); its advantage over random-2000 becomes clear from 51 evaluations onward. At 206 it beats random-2000 but not SA-2000 on cell.
- Phase R closed loop: the detected-mask QoS is 0.17 pt *lower* (better) than the oracle on cell and identical on site. This is measurement-noise randomness on the 75% subset, not evidence that detector errors help; the control mask is exact on 92.6% of cell and 100% of site cases.

## Commands that work on this machine
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pytest -q tests\test_protocol.py
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
.\.venv\Scripts\python.exe scripts\train_sac_all.py --steps 150000 --threads 2
.\.venv\Scripts\python.exe -m son.evaluate_v3
powershell -ExecutionPolicy Bypass -File scripts\run_sac_v3.ps1
.\.venv\Scripts\python.exe scripts\validate_gain_banks.py
.\.venv\Scripts\python.exe -m son.evaluate_budget --split val --jobs 3
.\.venv\Scripts\python.exe -m son.evaluate_budget --split val --refill
.\.venv\Scripts\python.exe scripts\train_v3_all.py --reward b --steps 500000 --threads 2
.\.venv\Scripts\python.exe -m son.train_v3 --seed 42 --steps 500000 --reward b --threads 2
.\.venv\Scripts\python.exe -m son.detector_v3
.\.venv\Scripts\python.exe -m son.closed_loop_v3 --noise-db 1.5
.\.venv\Scripts\python.exe -m son.stress_v3
& "$env:USERPROFILE\.local\bin\colab.exe" run --gpu T4 --keep --timeout 0 -s son colab/build_gain_banks.py --seeds 301 302 303
& "$env:USERPROFILE\.local\bin\colab.exe" stop -s son
```

## NEXT_PHASE checklist (K–S)
- [x] K protocol + guard
- [x] L 19 new layouts
- [x] M budget curve (val)
- [x] N RL v3 (N1–N7 as needed)
- [x] O detector v3
- [x] P stress tests
- [x] Q ablation
- [x] R final evaluation (once)
- [ ] S report/README/viva
- [x] `pytest -q` green (**58 passed** on 2026-12-08, fresh Python 3.12 venv)
- [x] no FROZEN item changed (`git diff archive/ data/gain_bank_clean.npz src/son/kpi.py` is empty)
