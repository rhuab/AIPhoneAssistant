param(
    [switch]$Clean
)

$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "_staging.ps1")
$repoRoot = Get-RepoRoot -ScriptRoot $PSScriptRoot

& (Join-Path $PSScriptRoot "deploy.ps1") @PSBoundParameters

$iscc = Get-Command iscc -ErrorAction SilentlyContinue
if (-not $iscc) {
    throw "Inno Setup compiler (iscc) not found on PATH. Install Inno Setup 6, then run: iscc packaging/installer.iss"
}

Set-Location $repoRoot
Write-Host "Building installer with Inno Setup..."
& iscc packaging/installer.iss | Out-Host
$setup = Join-Path $repoRoot "dist\AIPhoneAssistant-Setup.exe"
if (-not (Test-Path $setup)) {
    throw "Installer build failed; expected $setup"
}
Write-Host "Package output: $setup"