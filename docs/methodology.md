# Methodology & Scenario History

## 1. Network & Ray-Tracing Setup
We simulate a 3-site × 3-sector (9-cell) 5G NR network at 3.5 GHz (20 MHz bandwidth, 52 PRBs) in Sionna's Florence 3D urban scene:
- **Site0**: `(-75, -55, 38 m)`
- **Site1**: `(100, -60, 36 m)`
- **Site2**: `(0, 110, 35 m)`
- Sector azimuths: `0°`, `120°`, `240°`; discrete downtilt levels: `{0°, 5°, 10°, 15°, 20°}`; transmit power range: `[34, 48] dBm` (default `10°`, `40 dBm`; failed cells `-100 dBm`).

## 2. Honest Scenario History (v1 → v2)
### Initial v1 Failure (31% → 31%)
Our first RL attempt used the original tower heights (`38 m`, `28 m`, `25 m`) and all 100 UEs (including indoor-trapped UEs). Under single-cell outages, RLF stayed flat at `31% → 31%` because:
1. Lower towers (`25–28 m`) were shadowed by Florence building rooftops, preventing neighboring sites from reaching the outaged street.
2. Indoor-trapped UEs remained in outage regardless of neighbor tilt/power changes.

### Clean Rooftop Setup (v1)
To isolate recoverable outdoor street coverage, Site1 and Site2 were raised to `36 m` and `35 m`, and UEs were filtered to outdoor street UEs (`max RSRP >= -112 dBm` at `10° / 43 dBm`). On this clean scene (`gain_bank_clean.npz`, 86 UEs), PPO v1 reduced full-site QoS outage (`Site0`: 29.1% → 14.0%, `Site1`: 27.9% → 15.1%, `Site2`: 40.7% → 23.3%), but still had key limitations:
- Trained only on full-site outages with a scalar `site_id` observation (worsened 2 of 9 single-sector outages).
- Reward optimized hard RLF (`SINR < -6 dB`) while evaluation reported QoS outage (`SINR < 3 dB` or `RSRP < -100 dBm`).
- Single static 86-UE layout (no held-out generalization test).
- Reduced `Site2` throughput (`165.6 → 158.4 Mbps`).
- Fault detector v1 was trained on the old 25–28 m / 100-UE distribution and was not connected to PPO.

### v2 Fixes
1. **9-dim Failed-Cell Mask:** Replaced `site_id` with a 9-dim binary `failed_mask` and trained on a 50/50 mix of single-sector and full-site outages (`src/son/envs.py`).
2. **Aligned Reward:** Directly rewards QoS outage reduction, mean SINR, and total throughput with a small excess-power penalty (`docs/reward.md`).
3. **Multi-Layout Generalization:** Generated 8 independent UE-layout gain banks on Colab T4 (`42, 101–104` for training; `201–203` held out for testing).
4. **Closed-Loop Detector v2:** Regenerated `data/son_dataset_v2.csv` from the clean gain banks, trained `models/fault_detector_v2.pkl` on train layouts only, and connected its predicted `failed_mask` to PPO v2 (`src/son/closed_loop.py`).
5. **Honest Inference Timing:** Reported latencies are **decision inference times** on precomputed KPIs/channel gains (milliseconds), not end-to-end physical network reconfiguration or ray-tracing times.

## 3. Optional SAC v3 Experiment
To test whether an off-policy algorithm closes the gap to `random_search`, we trained SAC v3 (`stable_baselines3.SAC`, MLP `[128, 128]`, `lr=3e-4`, `buffer_size=300k`, `learning_starts=5k`, `batch_size=128`, `tau=0.005`, `gamma=0.99`, `train_freq=2`, `gradient_steps=1`, automatic entropy tuning, 150,000 steps per seed, 5 seeds, CPU). Training used only layouts `42, 101–104`; layouts `201–203` were used once for the final evaluation and never for hyperparameter selection.

SAC v3 reached `20.60 ± 1.26%` QoS outage on single-sector outages and `22.51 ± 0.63%` on full-site outages (`results/tables/comparison_v3.md`). This is better than `no_action`, `max_power`, and `greedy_tilt`, but worse than PPO v2 (`18.28%` / `21.08%`) and `random_search` (`14.57%` / `18.59%`). The negative result is reported rather than hidden; a likely reason is that SAC learns one amortized continuous controller, while `random_search` performs a per-scenario best-of-2000 search and PPO v2's on-policy updates fit this short-horizon task better.
