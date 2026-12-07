# STATUS

## Current owner / last agent: Antigravity, 2026-12-07 16:29

## NEXT ACTION
User needs to complete Google OAuth sign-in for `google-colab-cli` (run `colab run --gpu T4 colab\hello_gpu.py`) or run `colab/build_gain_banks.py` manually on Colab T4 GPU per `docs/colab_manual.md` to finish Phases C & D.

## Phase table
| Phase | Status | Artifact paths | Key numbers / notes |
|---|---|---|---|
| Baseline (v1) | DONE | `archive/original_notebooks/*`, `data/son_dataset.csv`, `data/gain_bank_clean.npz`, `models/fault_detector.pkl`, `models/ppo_son_agent.zip` | Detector v1 RF+delta macro-F1 0.881; PPO v1 QoS outage: Site0 14.0%, Site1 15.1%, Site2 23.3% (86 static UEs) |
| A | DONE | `.gitignore`, `requirements.txt`, `STATUS.md`, `src/son/__init__.py`, `data/`, `models/`, `archive/original_notebooks/` | Repo skeleton created, originals moved intact, git initialized |
| B | DONE | `pyproject.toml`, `src/son/config.py`, `src/son/kpi.py`, `src/son/gain_bank.py`, `tests/test_kpi.py` | `pytest -q`: 7 passed; reproduces v1 QoS outage (29.1->14.0, 27.9->15.1, 40.7->23.3) and Site2 TP 158.4 Mbps |
| C | IN_PROGRESS | `colab/hello_gpu.py`, `docs/colab_manual.md` | `uv tool install google-colab-cli` (v0.8.1) & `colab --help` work natively on Windows; waiting for user OAuth login to test `colab run --gpu T4 colab\hello_gpu.py` |
| D | TODO | `data/gain_bank_seed*.npz`, `colab/build_gain_banks.py` | `colab/build_gain_banks.py` prepared (8 seeds: 42, 101-104 train; 201-203 test) |
| E | TODO | `src/son/envs.py`, `docs/reward.md`, `tests/test_env.py` | - |
| F | TODO | `src/son/baselines.py`, `results/tables/baselines.csv` | - |
| G | TODO | `src/son/train_ppo.py`, `models/ppo_v2_*.zip` | - |
| H | TODO | `src/son/detector.py`, `src/son/closed_loop.py`, `models/fault_detector_v2.pkl` | - |
| I | TODO | `README.md`, `docs/methodology.md`, `docs/results.md`, `scripts/run_all.ps1` | - |

## In-progress marker
Phase C: `google-colab-cli==0.8.1` is installed and `colab --help` works on Windows. Needs user browser OAuth login to verify `colab run --gpu T4 colab\hello_gpu.py` (or fallback to `docs/colab_manual.md`).

## Decisions
1. Repo root is `C:\Users\Ezzat-PC\Desktop\Project` (files moved from `drive-download-20261207T132835Z-1-001/` into `data/`, `models/`, and `archive/original_notebooks/`).
2. `demo_dashboard_Site0.png` and `demo_dashboard_Site1.png` were moved to `archive/original_notebooks/` as original v1 artifacts.
3. Created `.venv` with native Windows Python 3.12 (`py -3.12 -m venv .venv`) instead of MSYS2 Python so prebuilt CPU PyTorch and scientific wheels install cleanly.
4. Installed `google-colab-cli==0.8.1` via `uv tool install google-colab-cli`; CLI runs on Windows, pending OAuth test.

## Known issues / failed attempts
- None yet.

## Commands that work on this machine
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pytest -q
colab --help
```
