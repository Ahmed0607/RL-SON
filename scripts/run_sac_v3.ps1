<#
.SYNOPSIS
Reproduce the optional SAC v3 comparison on held-out layouts 201-203.
Trains 5 seeds in parallel, then writes results/tables/comparison_v3.* and
results/figures/before_after_bars_v3.png / learning_curve_sac_v3.png.
Skips steps whose output artifacts already exist (pass -Force to regenerate).
#>
param(
    [switch]$Force,
    [int]$Steps = 150000,
    [int]$Threads = 2
)

$ErrorActionPreference = "Stop"
$py = ".\.venv\Scripts\python.exe"
$forceFlag = if ($Force) { @("--force") } else { @() }

Write-Host "=== 1. Training SAC v3 across 5 seeds (parallel) ===" -ForegroundColor Cyan
& $py scripts\train_sac_all.py --steps $Steps --threads $Threads @forceFlag
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== 2. Evaluating SAC v3 vs baselines / PPO v2 on held-out layouts ===" -ForegroundColor Cyan
& $py -m son.evaluate_v3 @forceFlag
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== SAC v3 pipeline finished successfully! ===" -ForegroundColor Green
