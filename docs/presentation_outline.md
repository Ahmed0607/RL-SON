# Presentation Outline — 15 Slides

Every slide names the exact figure/table file it uses. All referenced files exist in the
repo. Numbers match `results/tables/*.md`; derived gaps are in
`results/tables/phase_s_derived_gaps.csv`.

---

## Slide 1 — Title and honest headline
- 5G self-healing SON: detect an outage, then re-point tilt/power on surviving cells.
- PPO gives a good configuration in **about 6 network evaluations**.
- It does **not** beat 2,000-evaluation search; the hybrid closes most of the gap.
- **File:** `results/tables/final_comparison.md`

## Slide 2 — Why outage compensation is hard
- Raising power adds interference; tilt is the useful lever.
- Classical per-scenario search is strong but expensive.
- The gap between learned and exhaustive search is the question.
- **File:** `results/figures/before_after_bars_v3.png`

## Slide 3 — System architecture
- Detector → control mask → PPO → best-of-5 → optional annealing refinement.
- Failed cell stays physically at −100 dBm even if the detector misses it.
- The controller consumes a safe "failed or partial" mask.
- **File:** `docs/REPORT.md` (Mermaid diagram, §2)

## Slide 4 — Simulator and honest scenario history
- Sionna Florence scene, 9 cells, 3.5 GHz / 20 MHz, 5 tilts × 6 powers.
- First attempt: 31 % → 31 % on the original heights; setup was changed, not hidden.
- Raised rooftops + outdoor UE filter made neighbour compensation physically possible.
- **File:** `results/figures/demo_Site0_Sec1.png`

## Slide 5 — Protocol: train / validation / test
- Train 21 layouts, validate on 401–403, test on 201–203 **once**.
- One evaluation = one candidate configuration for all 9 cells.
- PPO best-of-5 = 6 points on the budget curve.
- **File:** `results/tables/final_budget.md`

## Slide 6 — Detector v3
- Random forest, 4 classes (healthy / failed / partial / degraded neighbour).
- Validation macro-F1 **0.8925**, accuracy 0.9581.
- −20 dB partial faults are nearly indistinguishable from full outages.
- **Files:** `results/figures/detector_v3_confusion_matrix.png`,
  `results/tables/detector_v3_val.md`

## Slide 7 — PPO v3 learning
- Discrete MultiDiscrete action space, 83-dim observation, 5 seeds × 500k steps.
- Best-of-5: 19.00 ± 0.51 cell / 22.17 ± 0.52 site on validation.
- Best-of-5 helps every configuration.
- **File:** `results/figures/learning_curve_ppo_v3.png`

## Slide 8 — Equal-evaluation curve on validation
- At 5 evaluations random search is strongest; PPO-6 already beats it.
- From ~500 evaluations SA dominates (8.98 / 14.69 at 2,000).
- The old "20k random = upper bound" label was wrong and removed.
- **Files:** `results/figures/budget_curve_val_v3.png`,
  `results/tables/budget_curve_val.md`

## Slide 9 — Final test: head-to-head
- PPO best-of-5 17.02 / 21.68; random-2000 14.57 / 18.59; SA-2000 8.27 / 15.29.
- PPO beats greedy tilt, max power and no action.
- PPO does not beat long search.
- **Files:** `results/figures/final_comparison.png`,
  `results/tables/final_comparison.md`

## Slide 10 — Budget curve and hybrid on test
- Hybrid at 26/51/96/206 evaluations: 14.81 → 9.66 cell, 19.48 → 15.39 site.
- Hybrid-206 beats random-2000, ties SA-2000 on site, is 1.40 pt worse on cell.
- SA-500 (9.34 cell) is already slightly better than hybrid-206.
- **Files:** `results/figures/final_budget.png`,
  `results/tables/final_budget.md` (hybrid rows: `final_hybrid.md`)

## Slide 11 — Statistical honesty
- Paired bootstrap, 10,000 resamples over 27 cell / 9 site units.
- PPO is worse than random-2000 by +2.46 / +3.09 pt and SA-2000 by +8.76 / +6.40.
- Hybrid-206 vs SA-2000: cell +1.40 (CI 0.56–2.20), site +0.10 (CI −1.46–1.50).
- **File:** `results/tables/final_bootstrap.md`

## Slide 12 — Closed loop on test
- Detector-driven QoS vs oracle: cell −0.17 pt, site 0.00 pt — "no measurable loss".
- Control mask exact 92.59 % cell / 100 % site; failed-only mask 70.37 % cell.
- The negative gap is noise; never claim "better than the oracle".
- **Files:** `results/figures/final_closed_loop.png`,
  `results/tables/final_closed_loop.md`

## Slide 13 — Stress tests of frozen agents
- Double-cell 16.74; UE 50 % 13.82 / 21.27; UE 75 % 15.70 / 20.30.
- Start 10°/43 dBm 17.19 / 21.89; detector noise flat at 15.90 / 19.97.
- Every stress row stays 15–20 points better than no action.
- **Files:** `results/figures/final_stress.png`,
  `results/tables/final_stress.md`

## Slide 14 — Ablation and negative results
- Continuous actions tie discrete; old 36-dim observation costs 0.63 pt cell.
- Rewards a/b/c within one seed std; b is a default, not a measured win.
- SAC v3 (20.60 / 22.51) did not beat PPO v2 or random-2000.
- **Files:** `results/figures/ablation.png`,
  `results/tables/ablation_val.md`, `results/tables/comparison_v3.md`

## Slide 15 — Conclusions and limitations
- Defensible claim: good configuration in ~6 evaluations; hybrid competitive at 206 on site.
- Do not claim the +1.5 pt target was met (validation miss 0.42; test cell CI upper 2.20).
- Detector failed-mask 70.37 % on test cell; -20 dB partials are the hard boundary.
- **Files:** `results/tables/final_bootstrap.md`,
  `results/tables/final_manifest.json`
