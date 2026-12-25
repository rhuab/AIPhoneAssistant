$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$modelMarker = Join-Path (Get-Location) "models\large-v3-turbo\model.bin"
if (-not (Test-Path $modelMarker)) {
    throw "Bundled ASR model missing: $modelMarker"
}
py -3.12 -m pip install -e ".[dev]" | Out-Host
py -3.12 -m PyInstaller packaging/phone_assistant.spec --noconfirm
$distModels = Join-Path (Get-Location) "dist\phone-assistant\models"
if (Test-Path $distModels) {
    Remove-Item -Recurse -Force $distModels
}
Copy-Item -Path (Join-Path (Get-Location) "models") -Destination $distModels -Recurse
Write-Host "Build output: dist/phone-assistant"
Write-Host "Optional installer: iscc packaging/installer.iss (requires Inno Setup)"