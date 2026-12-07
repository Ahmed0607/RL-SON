# 5G Self-Healing SON with Reinforcement Learning

Closed-loop 5G Self-Organizing Network (SON) outage compensation using a Random Forest fault detector (`fault_detector_v2.pkl`) and a PPO reinforcement learning agent (`ppo_v2_seed*.zip`) evaluated on 3D ray-traced Sionna channel gain banks (3 sites × 3 sectors = 9 cells, 3.5 GHz, 20 MHz).

## Architecture

```mermaid
flowchart LR
    A["Outage Occurs (1 cell or 3-cell site)"] --> B["KPI Measurement (RSRP, SINR, RLF, Loads)"]
    B --> C["RF Fault Detector v2 (+ Baseline Deltas)"]
    C -->|"9-dim failed_mask"| D["PPO v2 Compensation Agent"]
    D -->|"9 Tilts (0..20 deg) + 9 Powers (34..48 dBm)"| E["5G Network (Gain Bank)"]
    E -->|"Updated QoS Outage, SINR, Throughput"| B
```

## Quick Start (Windows PowerShell)

```powershell
# 1. Create and activate Python 3.12 virtual environment
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install CPU PyTorch first, then project dependencies
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e . --no-deps

# 3. Run unit tests (including v1 reference reproduction & SB3 check_env)
pytest -q

# 4. Reproduce all tables, models, and figures (skips existing artifacts unless -Force)
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1

# 5. Optional SAC v3 sweep + held-out comparison (long; parallel CPU training)
powershell -ExecutionPolicy Bypass -File scripts\run_sac_v3.ps1
```

Generate a single-scenario closed-loop street-map demo:
```powershell
python -m son.closed_loop --fail Site0_Sec1 --out results\figures\demo_Site0_Sec1.png
```

Presentation notebook (thin, read-only, imports from `src/son`): `notebooks\01_Closed_Loop_Presentation.ipynb`. Open it with Jupyter or VS Code and run all cells; it loads `fault_detector_v2.pkl` + `ppo_v2_seed42.zip` and displays the held-out tables/figures.

## Held-Out Evaluation Results (Seeds 201, 202, 203)

All numbers below are generated directly from `results/tables/comparison_heldout.md`, `results/tables/closed_loop_heldout.md`, and `results/tables/comparison_v3.md`. PPO v2 and SAC v3 are reported as **mean ± std** over 5 training seeds (`42, 101, 202, 303, 404`).

### Baselines vs. PPO v1 vs. PPO v2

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

### SAC v3 (Optional Improvement)

The optional SAC experiment trained 5 seeds (`42, 101, 202, 303, 404`) for 150,000 steps each on the same training layouts (`42, 101–104`), then evaluated them once on held-out layouts `201–203` with the identical protocol. **SAC v3 did not beat `random_search`** and was slightly worse than PPO v2 on QoS outage, while still beating `no_action`, `max_power`, and `greedy_tilt`. Full table: [`results/tables/comparison_v3.md`](results/tables/comparison_v3.md).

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

### Closed-Loop End-to-End (Detector v2 → PPO v2)

| Outage   |   Mask Exact Match (%) |   QoS Before (%) | QoS After Closed-Loop (%)   |   SINR Before (dB) | SINR After (dB)   |   TP Before (Mbps) | TP After (Mbps)   |
|:---------|-----------------------:|-----------------:|:----------------------------|-------------------:|:------------------|-------------------:|:------------------|
| cell     |                    100 |            35.62 | 18.28 ± 1.14                |               7.62 | 12.15 ± 0.15      |             277.82 | 303.21 ± 9.73     |
| site     |                    100 |            35.22 | 21.08 ± 0.48                |               2.66 | 8.16 ± 0.26       |             224.27 | 246.13 ± 8.79     |

## Key Figures

- **PPO v2 Learning Curve (5 seeds):** [learning_curve_ppo_v2.png](results/figures/learning_curve_ppo_v2.png)
- **Before/After Compensation Comparison:** [before_after_bars.png](results/figures/before_after_bars.png)
- **SAC v3 Learning Curve (5 seeds):** [learning_curve_sac_v3.png](results/figures/learning_curve_sac_v3.png)
- **SAC v3 vs Baselines Comparison:** [before_after_bars_v3.png](results/figures/before_after_bars_v3.png)
- **Closed-Loop Street Map Demo (`Site0_Sec1`):** [demo_Site0_Sec1.png](results/figures/demo_Site0_Sec1.png)
- **Fault Detector v2 Confusion Matrix:** [detector_v2_confusion_matrix.png](results/figures/detector_v2_confusion_matrix.png)

## Honest Limitations & Notes

1. **Random Search vs. PPO v2 vs. SAC v3:** On held-out layouts, `random_search` (2000 evaluations per outage) still achieves lower QoS outage (`14.57%` cell / `18.59%` site) than PPO v2 (`18.28%` cell / `21.08%` site) and the optional SAC v3 (`20.60%` cell / `22.51%` site), because random search exhaustively samples 2000 joint configurations for each specific outage. PPO v2 decisively outperforms `no_action`, `max_power`, `greedy_tilt`, and `ppo_v1` on single-sector outages, achieves the highest Mean SINR on cell outages (`12.15 dB`) and highest throughput on site outages (`246.13 Mbps`), and produces a configuration in a single forward pass (decision inference time in milliseconds on precomputed KPIs). SAC v3 was trained for 150,000 steps per seed on the same training layouts and still did not close the gap; this negative result is reported honestly in [`docs/results.md`](docs/results.md).
2. **Discrete Tilt Granularity:** Tilts are restricted to 5 discrete levels (`0°, 5°, 10°, 15°, 20°`).
3. **Outdoor Street UEs & Rooftop Heights:** As documented in [docs/methodology.md](docs/methodology.md), evaluation uses outdoor street UEs (`max RSRP >= -112 dBm` at `10°/43 dBm`) and raised rooftop heights (`38/36/35 m`), where neighbor tilt/power compensation is physically effective.
4. **Documentation:** See [docs/methodology.md](docs/methodology.md), [docs/reward.md](docs/reward.md), and [docs/results.md](docs/results.md).
