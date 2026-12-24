$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
py -3.12 -m pip install -e ".[dev]" | Out-Host
py -3.12 -m PyInstaller packaging/phone_assistant.spec --noconfirm
Write-Host "Build output: dist/phone-assistant"
Write-Host "Optional installer: iscc packaging/installer.iss (requires Inno Setup)"