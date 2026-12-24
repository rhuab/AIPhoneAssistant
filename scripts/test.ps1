$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PHONE_ASSISTANT_MOCK = "1"
$env:QT_QPA_PLATFORM = "offscreen"
py -3.12 -m pip install -e ".[dev]" | Out-Host
py -3.12 -m pytest