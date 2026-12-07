# AGENTS.md — 5G Self-Healing RL Project (read fully before doing anything)

You are continuing a college ML project, not starting one. A large part is already done and works. **Do not restart, re-create, or overwrite finished work.** Your job is to finish the remaining items below, organize the repo, and produce clear, reproducible results.

This file is for Antigravity agents and OpenCode (DeepSeek) agents. Both read `AGENTS.md`. If you are a weaker/smaller model: work in small steps, one phase at a time, and write progress to `STATUS.md` after every step so you can recover after losing context.

---

## 0. Goal

Build an RL agent that **compensates a cell/site outage by changing the transmit power and antenna tilt of neighboring cells**, in a 5G ray-traced simulation (3 sites x 3 sectors = 9 cells, 3.5 GHz, 20 MHz). A fault detector (ML) detects the outage, the RL agent (PPO) heals it, and everything is shown in a demo + report with honest baselines.

## 1. Environment rules (Windows, NO WSL)

The user has a vanilla Windows laptop. Everything must run in **PowerShell** on native Windows.

- Never write bash-only commands (`export`, `rm -rf`, `&&` chains for PS5, `source`, `chmod`, `/mnt/...`). Use PowerShell or, better, Python scripts.
- Use `pathlib.Path` for all paths. No hard-coded `/content/drive/...` or `C:\...`. Paths are relative to the repo root.
- Use a venv: `python -m venv .venv` then `.\.venv\Scripts\Activate.ps1` (or `uv venv` / `uv pip install -r requirements.txt` if `uv` exists).
- Open/write text files with `encoding="utf-8"` (the notebooks contain Arabic).
- Training for this project is light (see section 6). Prefer **CPU locally**; use cloud GPU only when section 6 says so.
- Do not run `pip install` of huge packages (torch CUDA, sionna) locally unless needed. Install CPU torch: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.

## 2. Anti-restart protocol (MOST IMPORTANT)

1. **First action in every session:** read `STATUS.md` and this file (and follow section 2b). If `STATUS.md` does not exist, create it from section 3 (copy the "already done" table and mark everything there as `DONE`).
2. Before doing any task, check its artifact exists and its checksum/metrics match `STATUS.md`. If it does, **skip it** and say "skipped, already done".
3. Never overwrite anything inside `data/`, `models/`, `archive/` or `results/` unless the task is explicitly in the TODO list. Any script that writes an artifact must refuse to overwrite an existing file unless called with `--force`.
4. New outputs go to new versioned names (e.g. `models/ppo_v2_siteandcell.zip`), never over the originals.
5. After each finished step: update `STATUS.md` (date, what, artifact path, key numbers) and `git commit` with a clear message. Initialize git if missing (`git init`). Do not commit `.venv/`, large caches, or secrets/tokens.
6. Do not "improve" things outside the current phase. Do not rename or reformat existing notebooks.
7. Never invent numbers. Every number in the README/report must come from a file in `results/`. If you could not run something, write "not run" — do not estimate.

## 2b. Sequential multi-agent handoff (Antigravity first, then OpenCode DeepSeek, never in parallel)

Only ONE agent works at a time. The next agent knows nothing except what is on disk, so **the repo is the memory**.

**Default split (change it in STATUS.md if the first agent has a reason):**
- **Antigravity agent (stronger, runs first):** Phases A–F (skeleton, `kpi.py` + tests, Colab test, gain banks, new env, baselines). These need design decisions; do them carefully.
- **OpenCode + DeepSeek (runs second, 200k context):** Phases G–I (PPO v2 training sweeps, detector v2 + closed loop, README/results). These are mostly running defined scripts and writing results.
- If Antigravity runs out of quota/context mid-phase, it must stop cleanly (below). DeepSeek then resumes that same phase; it does not restart it. If Antigravity finishes early, it may continue into G.

**Required `STATUS.md` structure** (create it in Phase A; keep these headings exactly):
```
# STATUS
## Current owner / last agent: <Antigravity|OpenCode-DeepSeek>, <date time>
## NEXT ACTION (one concrete sentence; the next agent starts here)
## Phase table  (A..I: TODO | IN_PROGRESS | DONE, + artifact paths + key numbers)
## In-progress marker (if IN_PROGRESS: what exists on disk, what is missing, exact command to resume)
## Decisions (numbered, with reason)
## Known issues / failed attempts (so nobody repeats them)
## Commands that work on this machine (copy-paste, PowerShell)
```

**Clean stop rule (do this whenever you are about to run out of context, quota, or time):**
1. Save partial work to disk (never leave results only in the chat).
2. `git add -A; git commit -m "WIP phase X: <state>"`.
3. Update `STATUS.md`: set the phase to IN_PROGRESS, fill "NEXT ACTION" and "In-progress marker".
4. Write a short summary in the chat, then stop.

**On start, the incoming agent must:** read `AGENTS.md` and `STATUS.md`, run `git log --oneline -15` and `git status`, run `pytest -q` if tests exist, confirm the last DONE phase's artifacts exist, then execute "NEXT ACTION". If a long job was cut off (training, Colab), check for partial outputs and resume instead of restarting.

**Context budget rules (200k window; apply to every agent, essential for DeepSeek):**
- Never read whole notebooks or `.ipynb` JSON (they are huge, contain base64 images). Extract code cells with a small script or read only specific cells.
- Never `cat`/print a whole CSV, npz, pkl or log. Use `head`, `Select-Object -First 20`, `df.head()`, `df.describe()`, `np.load(...).files` and shapes.
- Redirect long command output to a file in `results/runs/.../logs/` and read only the last 30 lines (`Get-Content -Tail 30`).
- Run PPO/training with `verbose=0` plus a CSV logger, not progress bars in chat.
- Work on one phase per conversation if possible; after finishing a phase, update `STATUS.md`, commit, and tell the user it is safe to start a fresh session.
- Do not re-read files you just wrote. Keep a file's purpose in `STATUS.md`, not in your head.
- If you need facts about the original notebooks, use section 3 and 4 of this file first; open the originals only for a specific missing detail.

**Stop and ask the user (exceptions to "don't stop to ask"):**
- Google login/OAuth for the Colab CLI or Colab extension needs the user's browser. Prepare everything, tell the user exactly what to click, and wait.
- Anything that costs money (Colab Pro units, paid APIs) or deletes user files.
- A phase's acceptance test fails twice for the same reason (write the failure into STATUS.md "Known issues" first).

## 3. What is already DONE (do not redo)

| # | Item | Artifact (original, keep) | Key facts |
|---|------|---------------------------|-----------|
| 1 | Sionna ray-tracing simulator, 9 cells, 100 UEs, Florence scene | `network_env.py`, `1_5G_Simulator_and_DataGen.ipynb` | Tower pos/heights: Site0 (-75,-55,38), Site1 (100,-60,28), Site2 (0,110,25); tilt 8°, 43 dBm default |
| 2 | Fault dataset | `son_dataset.csv` | 4185 rows x 13 cols, 3 classes: 0 normal, 1 failed, 2 degraded neighbor |
| 3 | Fault detector | `fault_detector.pkl`, `02_Fault_Detection_ML.ipynb` | IsoForest F1 0.652; RF macro-F1 0.823; RF + baseline-delta features macro-F1 **0.881** (Failed class P 0.77 / R 0.73) |
| 4 | 3D gain bank (rooftop heights 36/35 m, 5 tilts 0/5/10/15/20°, 86 outdoor UEs) | `gain_bank_clean.npz` | keys: `outdoor_idx`, `tilt_0..tilt_20`, each (86, 9) |
| 5 | PPO agent v1 (site outages only) | `ppo_son_agent.zip`, `03_RL_Compensation_Agent.ipynb` | Action: 9 tilt idx + 9 powers (34–48 dBm). 20k steps |
| 6 | Closed-loop demo notebook | `04_Closed_Loop_Demo.ipynb`, `demo_dashboard_Site0.png`, `demo_dashboard_Site1.png` | Uses detector + PPO + gain bank |

Reference results of PPO v1 (QoS outage % = SINR<3 dB or RSRP<-100 dBm, 86 static UEs). These were **independently reproduced**; v2 must be compared against them:

| Failed | No action | PPO v1 | All neighbors 48 dBm | Best of 2000 random configs |
|---|---|---|---|---|
| Site0 | 29.1 | 14.0 | 26.7 | 11.6 |
| Site1 | 27.9 | 15.1 | 26.7 | 8.1 |
| Site2 | 40.7 | 23.3 | 38.4 | 25.6 |
| Single sectors (9) | 31–51 | helps 7/9, **worse on 2** (e.g. Site1_Sec1: 36.0 → 41.9) | ≈ no action | 7–19, best everywhere |

Lesson: raising power barely helps (adds interference); **tilt is the useful lever**; random search currently beats PPO, so PPO v1 is not yet convincing.

## 4. Known problems = the TODO list

Fix these, in this order. Each has an acceptance criterion.

1. **Single-sector outages were never trained.** Observation only has the site id; training only used full-site outages. → Observation must contain a 9-dim failed-cell mask (not the site id). Train on a mix: 1 random sector, or 3 sectors of one site.
2. **Reward ≠ reported metric.** Reward uses hard RLF (SINR<-6 dB); reports use QoS outage (SINR<3 dB / RSRP<-100). → Pick ONE primary metric (QoS outage) and put it in the reward, plus mean SINR and a small power penalty. Document the formula in `docs/reward.md`.
3. **Single static scene.** Train and test use the same 86 UEs. → Randomize UE layouts each episode (resample users; since the gain bank is per-UE, regenerate gain banks for several seeds, see section 6) and evaluate on **held-out seeds/layouts**. Minimum: 5 train layouts, 3 test layouts.
4. **Weak baselines.** → Implement and report: no-action, max-power, greedy tilt search (coordinate descent over the 5 tilts), random search (2000 samples), PPO v1, PPO v2. Report mean ± std over ≥5 training seeds for PPO v2.
5. **Detector not connected to the agent.** PPO is told which site failed. → In the closed loop, the failed-cell mask given to PPO must come from the **RF detector's predictions**. Report end-to-end results with detector errors included.
6. **Distribution shift.** The detector was trained on the original simulator data (towers 25–28 m, 100 UEs incl. indoor) but demoed on the "clean" bank (36/35 m, 86 outdoor UEs, 10°/40 dBm baseline). → Regenerate the fault dataset from the *same* clean gain bank/scene used by RL (cheap, uses the cached gain bank math, no ray-tracing needed per sample) and retrain the detector as `fault_detector_v2.pkl`. Keep v1.
7. **Scenario history must be documented.** The first RL attempt (9 single-cell outages, original heights) gave 31% → 31% (no effect); the setup was then changed (higher rooftops, outdoor-only UEs, new thresholds). → Explain this honestly in `docs/methodology.md` (why changed, what changed). Do not hide it.
8. **Remove false claims.** The "ms vs 5–30 min traditional SON" claim only times inference on precomputed gains. → Reword as "decision inference time" or measure properly. No unsupported claims.
9. **Throughput.** PPO v1 reduced throughput for Site2 (165.6 → 158.4 Mbps). → Report throughput and per-user SINR percentiles (5th/50th) too; add a throughput term or constraint if needed.

## 5. Target repo layout (make this, move files into it, keep originals)

```
5g-son-rl/
├─ AGENTS.md            # this file
├─ STATUS.md            # living progress ledger (agents update it)
├─ README.md            # project overview + final results tables + how to reproduce
├─ requirements.txt     # pinned, CPU-friendly
├─ .gitignore
├─ src/
│  └─ son/
│     ├─ config.py      # constants: cells, sites, thresholds, tilt levels, seeds, paths
│     ├─ kpi.py         # ONE pure-numpy KPI/SINR/RLF/QoS function (currently copy-pasted 4x in notebooks)
│     ├─ gain_bank.py   # load/build/validate gain banks (sionna import must be LAZY)
│     ├─ envs.py        # Gymnasium env (failed-cell mask observation)
│     ├─ detector.py    # dataset build + RF training + inference
│     ├─ baselines.py   # no-op, max-power, greedy, random search
│     ├─ train_ppo.py   # CLI: --seed --steps --out
│     ├─ evaluate.py    # CLI: writes results/tables/*.csv and figures
│     └─ closed_loop.py # detector -> PPO -> metrics
├─ scripts/             # PowerShell or Python wrappers (.ps1 / .py)
├─ colab/               # scripts that run on cloud GPU (section 6)
├─ data/                # son_dataset.csv, gain_bank_clean.npz (+ new banks)
├─ models/              # fault_detector.pkl (v1), ppo_son_agent.zip (v1), v2 files
├─ results/
│  ├─ tables/           # CSV + Markdown for every table
│  ├─ figures/          # PNG (dpi 200) for every plot
│  └─ runs/<date>_<name>/  # config.json + metrics + logs per run
├─ docs/                # methodology.md, reward.md, results.md
├─ notebooks/           # cleaned, thin notebooks that import from src/son (no logic copy-paste)
├─ archive/original_notebooks/  # untouched originals (01..04 .ipynb, network_env.py)
└─ tests/               # pytest: kpi sanity, env checker, gain-bank shapes
```

Move, don't delete. Use `git mv`. Put originals in `archive/original_notebooks/`.

## 6. GPU / Google Colab CLI

**Be honest about GPU need:** PPO with an MLP policy on a tiny numpy env runs fine on CPU (SB3 itself recommends CPU). The only truly heavy step is **Sionna ray-tracing** (building gain banks for new UE layouts/tilts/heights). Use the cloud GPU for: (a) building gain banks, (b) many-seed PPO sweeps in parallel if local is too slow. Do not use GPU for the rest.

Official tool: **Google Colab CLI** — https://github.com/googlecolab/google-colab-cli

**WARNING — its README says "Windows is not supported at this time" (Linux/macOS only).** The user has no WSL. So:

1. Try it natively first (this is allowed, just test it):
   ```powershell
   pip install uv
   uv tool install google-colab-cli
   colab --help
   ```
   If `colab --help` works, continue. Test with a trivial script before trusting it: `colab run --gpu T4 colab\hello_gpu.py` (prints `nvidia-smi`).
2. If it fails on Windows, **do not give up and do not silently fall back to CPU for GPU-only steps.** Use this fallback order and write which you chose in `STATUS.md`:
   - a. The official Colab extension for VS Code/Antigravity (open `colab/*.ipynb` and pick the Colab runtime), or
   - b. Manual Colab: upload `colab/build_gain_banks.ipynb` + `src/` zip to Colab, run, download outputs into `data/`. Provide the user a 5-line instruction in `docs/colab_manual.md`.
   - c. Evaluate third-party tools (e.g. `colabsh` on PyPI) only if a/b are impossible; they are unverified for Windows — state that.
3. Never put Google tokens, OAuth JSON or API keys in the repo. Never print them.

Commands (when the CLI works):
```powershell
colab new -s son --gpu T4                    # create a GPU session (T4 free tier; L4/A100 need paid)
colab upload -s son data\gain_bank_clean.npz /content/data/gain_bank_clean.npz
colab upload -s son colab\build_gain_banks.py /content/build_gain_banks.py
colab exec -s son -f colab\build_gain_banks.py
colab download -s son /content/out/gain_bank_seed1.npz data\gain_bank_seed1.npz
colab status -s son
colab stop -s son                            # ALWAYS stop when done (free tier quotas)
```
Rules for cloud runs:
- Scripts in `colab/` must be **self-contained and idempotent**: `pip install` what they need, skip outputs that already exist, write to `/content/out/`, and print a final line `DONE <artifact list>`.
- Run `colab stop` in a `finally`/after every job, including on failure.
- Download results, verify shapes/checksums locally, then update `STATUS.md`. Don't redo a cloud job whose output is already in `data/`.
- Colab sessions are ephemeral; never rely on Drive mounting (`google.colab.drive`) in scripts — that is why local files + `upload/download` are used.

## 7. Re-implement things that currently only work in Colab notebooks

The notebooks use `drive.mount`, `!pip install`, `display()`, and `ipywidgets`. These break on a local Windows machine and make results non-reproducible. Replace them:

- `drive.mount`, `/content/drive/...` → relative paths from `src/son/config.py`.
- `!pip install` → `requirements.txt`.
- `display(df)` tables (the notebook table outputs are **not saved anywhere**) → `df.to_csv('results/tables/<name>.csv')` **and** a Markdown version `df.to_markdown(...)` (add `tabulate`) pasted into `README.md`/`docs/results.md` by a script (`python -m son.evaluate --write-readme-tables`). Every table in the README must be produced by code, never typed by hand.
- Plots → saved PNGs in `results/figures/` (matplotlib `Agg` backend; never `plt.show()` only).
- `ipywidgets` dropdown demo → a CLI: `python -m son.closed_loop --fail Site0_Sec1 --out results/figures/demo_Site0_Sec1.png`, and keep a thin notebook for presentation.
- `network_env.py` imports `sionna` at top → make the import lazy so the RL/detector code runs on Windows without Sionna. Only `build_gain_banks` needs Sionna (on Colab).
- The same `evaluate_state`/KPI code is copy-pasted in notebook 3 and 4 and the env → one function in `kpi.py`, with a unit test that matches the v1 numbers above.
- Save raw fault-detector evaluation (confusion matrices, classification report) as files, not only screenshots.

## 8. Plan by phases (do in order; mark each DONE in STATUS.md)

| Phase | Work | Acceptance |
|---|---|---|
| A | Repo skeleton, move files, `requirements.txt`, git init, `STATUS.md` | tree matches section 5; originals intact |
| B | `kpi.py` + tests reproducing v1 table of section 3 (no-action / PPO v1 / baselines) | numbers match within 0.1 |
| C | Colab CLI test (section 6) + `docs/colab_manual.md` fallback | decision recorded in STATUS.md |
| D | Gain banks for ≥8 UE-layout seeds (Colab) | files in `data/`, shapes validated |
| E | New env (mask obs, QoS reward, random layouts) + tests (`check_env`) | passes |
| F | Baselines implemented, evaluated on held-out layouts | table in `results/tables/baselines.csv` |
| G | Train PPO v2, ≥5 seeds, CPU unless slow | learning curves + `ppo_v2_*.zip` |
| H | Detector v2 + closed-loop end-to-end | detector metrics + end-to-end table |
| I | README, `docs/methodology.md`, final tables/figures, honest limitations | all numbers traceable to `results/` |

If PPO v2 still does not beat random search / greedy search, **report that honestly** and try (in this order): bigger tilt set, more timesteps, SAC or TD3 instead of PPO, reward shaping, curriculum. Do not tune on the test layouts.

## 9. Final deliverables / definition of done

- `README.md` with: problem, architecture diagram (Mermaid is fine), how to reproduce on Windows (PowerShell commands), results tables (baselines vs PPO v2, mean ± std, held-out layouts), 3–4 figures (learning curve, before/after bars, street map with rescued users, detector confusion matrix), limitations.
- Every table/figure regenerable by one script: `scripts\run_all.ps1` (or `python scripts/run_all.py`) that **skips already finished steps**.
- `STATUS.md` fully up to date; every phase in section 8 marked DONE or with a clear reason why not.
- Tests pass: `pytest -q`.
- Git history with one commit per phase.

## 10. Style rules for agents

- Small, reviewable commits. English code/comments (README may add Arabic section if the user asks).
- Fixed seeds everywhere (`config.SEEDS`). Save the config of every run next to its results.
- If something is ambiguous, pick the most reasonable option, note it in `STATUS.md` under "Decisions", and continue — do not stop to ask except in the cases listed in section 2b ("Stop and ask the user").
- Leave the repo in a runnable state at every commit. The next agent may be a smaller model: prefer simple, explicit code and docstrings over clever code.
- Hand off cleanly: the last message of every session states the phase reached, the NEXT ACTION, and anything the user must do (e.g. Colab login).
- Never delete the user's files. Never run commands that touch anything outside the repo folder.
