# STATUS

## Current owner / last agent: Antigravity, 2026-12-07 16:12

## NEXT ACTION
Implement `src/son/config.py` and `src/son/kpi.py` plus unit tests in `tests/test_kpi.py` to reproduce the v1 reference table in `AGENTS.md` Section 3 (Phase B).

## Phase table
| Phase | Status | Artifact paths | Key numbers / notes |
|---|---|---|---|
| Baseline (v1) | DONE | `archive/original_notebooks/*`, `data/son_dataset.csv`, `data/gain_bank_clean.npz`, `models/fault_detector.pkl`, `models/ppo_son_agent.zip` | Detector v1 RF+delta macro-F1 0.881; PPO v1 QoS outage: Site0 14.0%, Site1 15.1%, Site2 23.3% (86 static UEs) |
| A | DONE | `.gitignore`, `requirements.txt`, `STATUS.md`, `src/son/__init__.py`, `data/`, `models/`, `archive/original_notebooks/` | Repo skeleton created, originals moved intact, git initialized |
| B | TODO | `src/son/config.py`, `src/son/kpi.py`, `tests/test_kpi.py` | - |
| C | TODO | `docs/colab_manual.md`, `colab/hello_gpu.py` | - |
| D | TODO | `data/gain_bank_seed*.npz`, `colab/build_gain_banks.py` | - |
| E | TODO | `src/son/gain_bank.py`, `src/son/envs.py`, `docs/reward.md`, `tests/test_env.py` | - |
| F | TODO | `src/son/baselines.py`, `results/tables/baselines.csv` | - |
| G | TODO | `src/son/train_ppo.py`, `models/ppo_v2_*.zip` | - |
| H | TODO | `src/son/detector.py`, `src/son/closed_loop.py`, `models/fault_detector_v2.pkl` | - |
| I | TODO | `README.md`, `docs/methodology.md`, `docs/results.md`, `scripts/run_all.ps1` | - |

## In-progress marker
None (Phase A complete).

## Decisions
1. Repo root is `C:\Users\Ezzat-PC\Desktop\Project` (files moved from `drive-download-20261207T132835Z-1-001/` into `data/`, `models/`, and `archive/original_notebooks/`).
2. `demo_dashboard_Site0.png` and `demo_dashboard_Site1.png` were moved to `archive/original_notebooks/` as original v1 artifacts.

## Known issues / failed attempts
- None yet.

## Commands that work on this machine
```powershell
python --version   # Python 3.12.12
git --version      # git version 2.52.0.windows.1
```
