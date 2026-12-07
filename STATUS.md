# STATUS

## Current owner / last agent: Antigravity, 2026-12-07 17:08

## NEXT ACTION
Write `README.md` and `docs/results.md` with tables generated from `results/tables/*.md`, add closed-loop smoke test, and run final `pytest -q` (Phase I).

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
| I | IN_PROGRESS | `README.md`, `docs/methodology.md`, `docs/results.md`, `scripts/run_all.ps1` | `docs/methodology.md` and `scripts/run_all.ps1` written; writing `docs/results.md` and `README.md` |

## In-progress marker
Phase I: finalizing `docs/results.md`, `README.md`, and running final `pytest -q`.

## Decisions
1. Repo root is `C:\Users\Ezzat-PC\Desktop\Project` (files moved from `drive-download-20261207T132835Z-1-001/` into `data/`, `models/`, and `archive/original_notebooks/`).
2. `demo_dashboard_Site0.png` and `demo_dashboard_Site1.png` were moved to `archive/original_notebooks/` as original v1 artifacts.
3. Created `.venv` with native Windows Python 3.12 (`py -3.12 -m venv .venv`) instead of MSYS2 Python so prebuilt CPU PyTorch and scientific wheels install cleanly.
4. Installed `google-colab-cli==0.8.1` via `uv tool install google-colab-cli`; OAuth succeeded and `colab run --gpu T4` works natively on Windows.
5. `SonCompensationEnv` uses 36-dim normalized observations (`failed_mask(9)`, `tilts_norm(9)`, `powers_norm(9)`, `cell_qos_ratios(9)`) and a reward combining QoS outage reduction (1.5x), mean SINR gain (0.3x), throughput gain (0.1x), and excess power penalty (0.05x).
6. Detector v2 (`son_dataset_v2.csv`, 2880 rows) is split strictly by UE-layout seed (train: 42, 101–104; test: 201–203) to avoid layout leakage.

## Known issues / failed attempts
- `colab new -s son --gpu T4` hung/timed out when piped; `colab run --gpu T4 --keep --timeout 0 -s son <script>` works reliably. Also, an existing unmanaged Colab T4 session must be stopped (`colab stop -s <id>`) before allocating a new free-tier T4.
- `random_search` (2000 samples per outage) still achieves lower QoS outage than PPO v2 (14.57% vs 18.28% on cell; 18.59% vs 21.08% on site), though PPO v2 achieves higher Mean SINR on cell outages (12.15 vs 10.66 dB), higher throughput on site outages (246.13 vs 240.42 Mbps), and single-pass decision inference in milliseconds. Reported honestly in `docs/results.md` and `README.md`.

## Commands that work on this machine
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pytest -q
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
```
