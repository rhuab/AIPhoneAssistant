$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PHONE_ASSISTANT_MOCK = "0"
if (-not $env:PHONE_ASSISTANT_DATA_DIR) {
    $env:PHONE_ASSISTANT_DATA_DIR = Join-Path (Get-Location) "data"
}
py -3.12 -m pip install -e ".[dev]" | Out-Host
py -3.12 -m phone_assistant