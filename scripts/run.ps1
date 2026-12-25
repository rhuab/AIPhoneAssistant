param(
    [switch]$SkipInstall,
    [switch]$Mock,
    [switch]$SkipSelfCheck
)

$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "_staging.ps1")
$repoRoot = Get-RepoRoot -ScriptRoot $PSScriptRoot
Set-Location $repoRoot

if (-not $env:PHONE_ASSISTANT_DATA_DIR) {
    $env:PHONE_ASSISTANT_DATA_DIR = Join-Path $repoRoot "data"
}
if ($Mock) {
    $env:PHONE_ASSISTANT_MOCK = "1"
} else {
    $env:PHONE_ASSISTANT_MOCK = "0"
}

if (-not $SkipInstall) {
    Write-Host "Installing / updating Python dependencies..."
    py -3.12 -m pip install -e ".[dev]" | Out-Host
} else {
    Write-Host "Skipping pip install (-SkipInstall)."
}

if (-not $Mock) {
    Invoke-AsrModelFetch -RepoRoot $repoRoot
}

if (-not $SkipSelfCheck) {
    Write-Host "Running startup self-check..."
    py -3.12 -c "from phone_assistant.settings.config import load_config; from phone_assistant.settings.self_check import run_self_check; from pathlib import Path; cfg=load_config(); print(run_self_check(cfg, Path(cfg['app']['resolved_data_dir'])))" | Out-Host
}

Write-Host "Launching AIPhoneAssistant from source..."
py -3.12 -m phone_assistant