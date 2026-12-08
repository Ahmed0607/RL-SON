# Viva Q&A — 25 Questions with Honest Answers

Every answer cites the table it relies on. In the answers, "cell" means single-sector
outage (27 test units) and "site" means full-site outage (9 test units); QoS is outage %,
lower is better. Most numbers come from `results/tables/final_*.md`; the few arithmetic
gaps come from `results/tables/phase_s_derived_gaps.csv`.

---

**1. What is the contribution in one sentence?**
A PPO agent produces a good tilt/power configuration after about **6 network
evaluations** (17.02 % cell / 21.68 % site on test), and a hybrid that warm-starts
simulated annealing from it reaches near-annealing quality with far fewer evaluations
(9.66 / 15.39 at 206 evaluations). PPO alone does **not** beat 2,000-evaluation search.
Source: `final_comparison.md`, `final_hybrid.md`, `final_bootstrap.md`.

**2. Why does random search and SA at 2,000 evaluations beat PPO?**
Because 2,000 evaluations is a per-scenario exhaustive search, while PPO is one amortized
policy that must work across all layouts and scenarios from a 6-evaluation episode. On
test, PPO best-of-5 is 17.02 / 21.68 versus random-2000 14.57 / 18.59 and SA-2000
8.27 / 15.29; the paired bootstrap puts PPO +2.46 / +3.09 pt behind random and
+8.76 / +6.40 behind SA, with CIs excluding zero. Source: `final_comparison.md`,
`final_bootstrap.md`.

**3. What does "evaluation" mean, and is the comparison fair?**
One evaluation = measuring the KPIs of one candidate configuration for all nine cells.
PPO best-of-5 = 5 policy steps; with the initial outage measurement it is plotted at 6.
Random/SA of size N = N candidates. The budget curve compares every method at the same
number of evaluations, which is the fair comparison. Source: `docs/protocol.md` §2,
`final_budget.md`.

**4. Why is the hybrid's cell gap 1.40, and why is SA-500 competitive?**
Hybrid-206 (9.66 cell) is better than random-2000 (14.57) but SA-2000 reaches 8.27, so the
bootstrap gap is **+1.40 pt cell (CI 0.56 to 2.20)**. SA-500 already reaches **9.34 cell**,
slightly better than hybrid-206; on cell the hybrid needs more than ~500 evaluations to
match annealing, while on site hybrid-206 (15.39) ties SA-2000 (15.29). Source:
`final_bootstrap.md`, `final_budget.md`, `phase_s_derived_gaps.csv`.

**5. Why did you not tune on the test layouts?**
The protocol reserves 201–203 for one final evaluation and uses 401–403 for every
development decision. Reward, ablation, stress and hybrid settings were all chosen on
validation, and `assert_no_test_seeds()` guards every entry point. The test run happened
exactly once. Source: `docs/protocol.md` §1, `final_manifest.json`.

**6. Why is the detected QoS 0.17 pt "better" than the oracle?**
It is not better; it is **no measurable loss**. Cell oracle 15.70 vs detected 15.53 (gap
−0.17), site 20.30 vs 20.30 (gap 0.00). The sign is measurement noise on the fixed 75 % UE
subset; the detector cannot improve the physical channel. Never claim "better than the
oracle". Source: `final_closed_loop.md`.

**7. Why is the detector-noise axis flat?**
Because the **control mask** (failed or partial) does not change at 0 / 1.5 / 3 dB for any
of the 36 validation combinations; failed cells have near-zero load and a >30 dB RSRP
drop, so the mask decision is robust even though the 4-class labels change. The flat
15.90 / 19.97 rows on test reflect that. Source: `stress_val.md`, `final_stress.md`,
`final_stress_raw.csv` vs `final_closed_loop.csv`.

**8. Why is the failed-mask match only ~70 %?**
A −20 dB partial reduction is physically almost indistinguishable from a full outage, so
the diagnostic **failed-only** mask is exact on 70.37 % of test cell cases (57.41-66.67 % for
single-cell validation scenarios). The safe **control mask** (failed or partial) is exact on
92.59 % of test cell cases and 100 % of site cases, and the closed loop uses that control
mask. Source: `final_closed_loop.md`, `detector_v3_mask_match_val.md`.

**9. Why keep reward b if the ablation shows no difference?**
Because reward b was selected on validation before the ablation and the three-arm
comparison is within one seed standard deviation (a 18.77 / 20.90, b 18.48 / 20.95,
c 18.76 / 21.07). It is a **defensible default, not a measured improvement**; we did not
retrain to chase a non-significant difference. Source: `ablation_val.md`.

**10. Why did SAC fail?**
SAC v3 (5 seeds × 150k steps, `train_freq=2`) reached 20.60 ± 1.26 cell / 22.51 ± 0.63
site — better than no action/max power/greedy but worse than PPO v2 (18.28 / 21.08) and
random-2000 (14.57 / 18.59). A plausible reason is that the short-horizon task favours
on-policy PPO updates, while SAC's off-policy replay and one amortized continuous
controller need more updates; `train_freq=1` was not run because it roughly doubles CPU
time and test tuning is forbidden. Source: `comparison_v3.md`, `docs/methodology.md` §3.

**11. What would you do next?**
Three defensible directions: (a) use the hybrid as the product and benchmark it against
SA at matched budgets on more layouts; (b) improve the detector's false-alarm rate on
healthy cells and its −20 dB partial boundary; (c) try a learned warm start with a proper
budget-aware objective. Do not claim PPO beats long search without new evidence. Source:
`final_bootstrap.md`, `final_closed_loop.md`, `detector_v3_val.md`.

**12. Does PPO beat classical methods at all?**
Yes, at **small budgets**: at 5–10 evaluations it beats random search and simulated
annealing (e.g. random-5 25.29 cell, SA-5 32.14, PPO-6 17.02), and it beats greedy tilt,
max power and no action from `final_comparison.md`. The win disappears at 2,000
evaluations. Source: `final_budget.md`, `final_comparison.md`.

**13. What was the +1.5 pt target, and was it met?**
The target was "within +1.5 pt of SA-2000 using ≤200 evaluations", set and judged on
**validation**. On validation hybrid-206 missed it on cell by 0.42 pt and met it on site.
On test the point estimates are inside 1.5 (cell +1.40, site +0.10), but the cell 95 % CI
upper bound is 2.20, so it is **not claimed as met**: point estimate within target on test,
but the target was set on validation and the CI exceeds it. Source:
`budget_curve_hybrid_val.md`, `budget_curve_val.md`, `final_bootstrap.md`,
`phase_s_derived_gaps.csv`.

**14. How large is the "~10× fewer evaluations" claim?**
206 vs 2,000 is 9.71× fewer. It holds best **on site against SA-2000** (15.39 vs 15.29, a
tie, with hybrid also beating SA-500 at 16.82). On cell it does **not** hold: SA-500 (9.34)
is already slightly better than hybrid-206 (9.66). State the scope. Source:
`final_budget.md`, `phase_s_derived_gaps.csv`.

**15. Does the detector hurt end-to-end QoS?**
No measurable loss: control-mask exact 92.59 % cell and 100 % site; QoS gap -0.17 pt cell
and 0.00 site. This is because misses land in the partial class (still excluded by the
control mask) and the failed cell stays physically at −100 dBm. Source:
`final_closed_loop.md`.

**16. How do you know the test run happened once?**
`final_manifest.json` records `"force": false`, `"force_reason": null`, the five PPO model
hashes and the detector hash; the run log is `results/runs/phase_r_final.txt`. No Phase S
step re-ran `son.evaluate_final`. Source: `final_manifest.json`.

**17. Are the baselines strong enough?**
Yes. We report no action, max power, greedy tilt, random search and simulated annealing,
at matched budgets. SA-2000 is the strongest and was adopted as the reference after Phase M
showed it beats a second 20k random draw (13.84 / 17.11). Source: `final_comparison.md`,
`budget_curve_val.md`.

**18. Why five seeds, and how large is the variance?**
Five agent seeds (42, 101, 202, 303, 404) give a mean ± std over training runs; PPO
best-of-5 is 17.02 ± 1.00 cell / 21.68 ± 0.96 site, which is small relative to the gaps to
search. The bootstrap additionally resamples 27 cell / 9 site scenario units, so it
captures scenario uncertainty, not training-seed variance. Source: `final_comparison.md`,
`final_bootstrap.md`.

**19. Why not run a 2,000-evaluation search inside the RL loop?**
Because the point is to avoid per-scenario exhaustive search; 2,000 evaluations is the
classical reference we compete against at equal budget, not a training signal. The hybrid
shows how to spend a limited extra budget locally. Source: `docs/protocol.md` §2,
`final_hybrid.md`.

**20. How exactly does the hybrid work?**
Take the PPO best-of-5 configuration, then run simulated annealing for extra budgets
B = 20/45/90/200, giving totals 26/51/96/206. It beats random-2000 from ~51 evaluations and
ties SA-2000 on site at 206. Source: `final_hybrid.md`, `final_bootstrap.md`.

**21. What is the difference between the failed mask and the control mask?**
The failed mask marks cells the detector believes are fully failed (the diagnostic output).
The control mask marks failed **or** partial cells and is what the controller consumes, so
a missed failed cell that is labelled partial is still excluded from healing. Source:
`final_closed_loop.md`, `detector_v3_mask_match_val.md`.

**22. Are double-cell outages harder?**
No for this agent: test double-cell outage is 16.74 % (vs in-distribution 17.02 cell),
because the oracle mask still shows the healthy cells and the policy can act on them; no
action is 32.41 %. This does not mean double faults are harmless. Source: `final_stress.md`.

**23. What happens with fewer UEs or a different start configuration?**
UE 50 % gives 13.82 / 21.27, UE 75 % 15.70 / 20.30, and start 10° / 43 dBm 17.19 / 21.89 —
all near the in-distribution 17.02 / 21.68, so the policy is not tuned to one density or
start point. Source: `final_stress.md`.

**24. What are the SINR and throughput trade-offs?**
PPO best-of-5 reaches mean SINR 11.53 dB (cell) and throughput 311.52 Mbps, versus no
action 7.62 dB / 277.82 Mbps; on site 6.80 dB / 245.84 Mbps versus 2.66 dB / 224.27 Mbps.
The 5th-percentile SINR is still low on site (−38.34 dB), so cell-edge users remain the
weak point. Source: `final_ppo.md`, `final_stress.md`.

**25. What should the reader *not* conclude?**
Do not conclude that PPO beats 2,000-evaluation search (it does not), that the target was
met on test (the cell CI exceeds 1.5), that the hybrid is 10× cheaper on cell (SA-500 is
already better), or that the detector is perfect (failed mask 70.37 % on test cell). The
honest claims are: good configuration in ~6 evaluations; hybrid competitive at 206 on site
but 1.40 pt behind SA on cell; no measurable closed-loop loss. Source:
`final_bootstrap.md`, `final_budget.md`, `final_closed_loop.md`.
