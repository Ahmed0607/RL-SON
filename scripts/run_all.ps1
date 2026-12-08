<#
.SYNOPSIS
Reproduce all 5G SON RL tables, models, and figures on Windows PowerShell.
Skips steps whose output artifacts already exist (pass -Force to regenerate).
Pass -IncludeSacV3 to also run the optional SAC v3 sweep and comparison.
#>
param(
    [switch]$Force,
    [switch]$IncludeSacV3,
    [switch]$IncludeAblation
)

$ErrorActionPreference = "Stop"
$py = ".\.venv\Scripts\python.exe"
$forceFlag = if ($Force) { @("--force") } else { @() }

Write-Host "=== 1. Running unit tests ===" -ForegroundColor Cyan
& $py -m pytest -q
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== 2. Evaluating baselines on held-out layouts (201-203) ===" -ForegroundColor Cyan
& $py -m son.baselines @forceFlag
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== 3. Training PPO v2 across 5 seeds ===" -ForegroundColor Cyan
& $py -m son.train_ppo --all-seeds --steps 60000 @forceFlag
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== 4. Evaluating baselines vs PPO v1 vs PPO v2 ===" -ForegroundColor Cyan
& $py -m son.evaluate @forceFlag
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== 5. Training Fault Detector v2 ===" -ForegroundColor Cyan
& $py -m son.detector @forceFlag
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== 6. Running Closed-Loop Evaluation & Demo Figure ===" -ForegroundColor Cyan
& $py -m son.closed_loop @forceFlag
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $py -m son.closed_loop --fail Site0_Sec1 --out results\figures\demo_Site0_Sec1.png
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if ($IncludeSacV3) {
    Write-Host "=== 7. Optional SAC v3 sweep + held-out comparison ===" -ForegroundColor Cyan
    & $py scripts\train_sac_all.py --steps 150000 --threads 2 @forceFlag
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $py -m son.evaluate_v3 @forceFlag
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if ($IncludeAblation) {
    Write-Host "=== 8. Optional Phase Q ablation on validation layouts (401-403) ===" -ForegroundColor Cyan
    & $py scripts\run_ablation.py --steps 200000 --workers 5 --threads 2 @forceFlag
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "=== All steps finished successfully! ===" -ForegroundColor Green
