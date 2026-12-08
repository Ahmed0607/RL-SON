<#
.SYNOPSIS
Reproduce the 5G SON RL tables, models and figures on Windows PowerShell.

.DESCRIPTION
Every step is skipped when its output artifact already exists. Pass -Force to
regenerate. Long v3 steps (budget curve, 5-seed PPO v3 retraining) are opt-in.

The Phase R final test evaluation is FROZEN: this script NEVER invokes
`son.evaluate_final`. It prints a reminder and exits that step.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1 -IncludeAblation
#>
param(
    [switch]$Force,
    [switch]$IncludeSacV3,
    [switch]$IncludeAblation,
    [switch]$IncludeBudget,
    [switch]$IncludeV3Training
)

$ErrorActionPreference = "Stop"
$py = ".\.venv\Scripts\python.exe"
$forceFlag = if ($Force) { @("--force") } else { @() }

function Invoke-Step {
    param(
        [string]$Name,
        [string]$Artifact,
        [scriptblock]$Action,
        [switch]$Always
    )
    if (-not $Force -and -not $Always -and (Test-Path $Artifact)) {
        Write-Host "=== ${Name}: skipped, already done ($Artifact) ===" -ForegroundColor DarkGray
        return
    }
    Write-Host "=== $Name ===" -ForegroundColor Cyan
    & $Action
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "=== 1. Running unit tests ===" -ForegroundColor Cyan
& $py -m pytest -q
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Invoke-Step "2. Baselines on held-out layouts (201-203)" "results\tables\baselines.csv" {
    & $py -m son.baselines @forceFlag
}

Invoke-Step "3. Training PPO v2 across 5 seeds" "models\ppo_v2_seed42.zip" {
    & $py -m son.train_ppo --all-seeds --steps 60000 @forceFlag
}

Invoke-Step "4. Baselines vs PPO v1 vs PPO v2" "results\tables\comparison_heldout.csv" {
    & $py -m son.evaluate @forceFlag
}

Invoke-Step "5. Training fault detector v2" "models\fault_detector_v2.pkl" {
    & $py -m son.detector @forceFlag
}

Invoke-Step "6. Closed-loop evaluation v2" "results\tables\closed_loop_heldout.csv" {
    & $py -m son.closed_loop @forceFlag
}

Invoke-Step "7. Demo figure (Site0_Sec1)" "results\figures\demo_Site0_Sec1.png" {
    & $py -m son.closed_loop --fail Site0_Sec1 --out results\figures\demo_Site0_Sec1.png
}

# ---------------------------------------------------------------------------
# v3 pipeline (Phases L-S)
# ---------------------------------------------------------------------------

Invoke-Step "8. Validate gain-bank inventory (Phase L)" "results\tables\gain_bank_inventory.csv" {
    & $py scripts\validate_gain_banks.py
}

if ($IncludeBudget) {
    Invoke-Step "9. Equal-evaluation budget curve on validation (Phase M)" "results\tables\budget_curve_val.csv" {
        & $py -m son.evaluate_budget --split val --jobs 3
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & $py -m son.evaluate_budget --split val --refill
    }
} else {
    Write-Host "=== 9. Budget curve: skipped (pass -IncludeBudget to run) ===" -ForegroundColor DarkGray
}

if ($IncludeV3Training) {
    Invoke-Step "10. Train PPO v3, 5 seeds, 500k steps (Phase N)" "models\ppo_v3_seed42.zip" {
        & $py scripts\train_v3_all.py --reward b --steps 500000 --threads 2
    }
} else {
    Write-Host "=== 10. PPO v3 training: skipped (pass -IncludeV3Training to run) ===" -ForegroundColor DarkGray
}

Invoke-Step "11. Train fault detector v3 (Phase O)" "models\fault_detector_v3.pkl" {
    & $py -m son.detector_v3
}

Invoke-Step "12. Closed loop v3 on validation (Phase O)" "results\tables\closed_loop_v3_val.csv" {
    & $py -m son.closed_loop_v3 --noise-db 1.5
}

Invoke-Step "13. Stress tests of frozen v3 agents (Phase P)" "results\tables\stress_val.csv" {
    & $py -m son.stress_v3
}

if ($IncludeAblation) {
    Invoke-Step "14. Phase Q ablation on validation layouts (401-403)" "results\tables\ablation_val.csv" {
        & $py scripts\run_ablation.py --steps 200000 --workers 5 --threads 2 @forceFlag
    }
} else {
    Write-Host "=== 14. Ablation: skipped (pass -IncludeAblation to run) ===" -ForegroundColor DarkGray
}

if ($IncludeSacV3) {
    Invoke-Step "15. Optional SAC v3 sweep + held-out comparison" "results\tables\comparison_v3.csv" {
        & $py scripts\train_sac_all.py --steps 150000 --threads 2 @forceFlag
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & $py -m son.evaluate_v3 @forceFlag
    }
} else {
    Write-Host "=== 15. SAC v3: skipped (pass -IncludeSacV3 to run) ===" -ForegroundColor DarkGray
}

Write-Host "=== 16. Phase R final test evaluation ===" -ForegroundColor Yellow
Write-Host "Phase R already executed; see final_manifest.json" -ForegroundColor Yellow
Write-Host "son.evaluate_final is intentionally NOT invoked by this script." -ForegroundColor Yellow

Write-Host "=== All requested steps finished successfully! ===" -ForegroundColor Green
