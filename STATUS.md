# STATUS

## Current owner / last agent: OpenCode-DeepSeek, 2026-12-07 18:59

## NEXT ACTION
All phases A–I plus the optional SAC v3 comparison are DONE. Safe to present results or try further optional RL work (reward shaping, TD3, or a continuous tilt grid); do not tune on held-out layouts 201–203.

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

## In-progress marker
None (all phases A–I plus optional SAC v3 complete).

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

## Known issues / failed attempts
- `colab new -s son --gpu T4` hung/timed out when piped; `colab run --gpu T4 --keep --timeout 0 -s son <script>` works reliably. Also, an existing unmanaged Colab T4 session must be stopped (`colab stop -s <id>`) before allocating a new free-tier T4.
- `random_search` (2000 samples per outage) still achieves lower QoS outage than PPO v2 (14.57% vs 18.28% on cell; 18.59% vs 21.08% on site), though PPO v2 achieves higher Mean SINR on cell outages (12.15 vs 10.66 dB), higher throughput on site outages (246.13 vs 240.42 Mbps), and single-pass decision inference in milliseconds. Reported honestly in `docs/results.md` and `README.md`.
- SAC v3 (5 seeds × 150k steps per seed, `train_freq=2`) is a negative result: 20.60 ± 1.26% cell / 22.51 ± 0.63% site QoS outage, i.e. better than `no_action`/`max_power`/`greedy_tilt` but behind PPO v2 (18.28/21.08) and clearly behind `random_search` (14.57/18.59). A `train_freq=1` SAC run was not attempted because it roughly doubles CPU time; do not tune this on layouts 201–203.
- `nbformat`/`nbconvert` are not installed in `.venv`; the presentation notebook was validated by JSON parsing plus executing all code cells with a stubbed `IPython.display`. It needs a Jupyter/VS Code kernel to render interactively.

## Commands that work on this machine
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pytest -q
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
.\.venv\Scripts\python.exe scripts\train_sac_all.py --steps 150000 --threads 2
.\.venv\Scripts\python.exe -m son.evaluate_v3
powershell -ExecutionPolicy Bypass -File scripts\run_sac_v3.ps1
```
