param(
    [switch]$SkipInstall,
    [switch]$Mock
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
if (-not $env:PHONE_ASSISTANT_DATA_DIR) {
    $env:PHONE_ASSISTANT_DATA_DIR = Join-Path (Get-Location) "data"
}
if ($Mock) {
    $env:PHONE_ASSISTANT_MOCK = "1"
}
if (-not $SkipInstall) {
    Write-Host "Installing / updating Python dependencies..."
    py -3.12 -m pip install -e ".[dev]"
} else {
    Write-Host "Skipping pip install (-SkipInstall)."
}
Write-Host "Running startup self-check..."
py -3.12 -c "from phone_assistant.settings.config import load_config; from phone_assistant.settings.self_check import run_self_check; from pathlib import Path; cfg=load_config(); print(run_self_check(cfg, Path(cfg['app']['resolved_data_dir'])))"
Write-Host "Launching AIPhoneAssistant UI..."
py -3.12 -m phone_assistant