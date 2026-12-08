param(
    [int]$Port = 8000,
    [string]$HostAddr = "127.0.0.1",
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $PythonExe)) {
    throw "Virtual environment not found at $PythonExe. Run 'uv venv --python 3.11 .venv' and install dependencies first."
}

$Url = "http://${HostAddr}:${Port}"
Write-Host "Starting 5G Self-Healing SON Interactive NOC GUI at $Url ..." -ForegroundColor Cyan

if (-not $NoBrowser) {
    Start-Job -ScriptBlock {
        param($TargetUrl)
        Start-Sleep -Seconds 2
        Start-Process $TargetUrl
    } -ArgumentList $Url | Out-Null
}

Push-Location $RepoRoot
try {
    & $PythonExe -m uvicorn gui.backend.app:app --host $HostAddr --port $Port
} finally {
    Pop-Location
}
