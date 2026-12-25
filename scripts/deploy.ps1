param(
    [switch]$Clean,
    [switch]$ForceBuild
)

$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "_staging.ps1")
$repoRoot = Get-RepoRoot -ScriptRoot $PSScriptRoot
Set-Location $repoRoot
$stagedDir = Get-StagedDir -RepoRoot $repoRoot

if ($Clean) {
    foreach ($path in @((Join-Path $repoRoot "dist"), (Join-Path $repoRoot "build"))) {
        if (Test-Path $path) {
            Remove-Item -Recurse -Force $path
        }
    }
}

Write-Host "Installing build dependencies (dev + asr)..."
py -3.12 -m pip install -e ".[dev,asr]" | Out-Host

Invoke-AsrModelFetch -RepoRoot $repoRoot
$modelMarker = Join-Path $repoRoot "models\large-v3-turbo\model.bin"
if (-not (Test-Path $modelMarker)) {
    throw "Local ASR model missing after download: $modelMarker"
}

$exePath = Join-Path $stagedDir "phone-assistant.exe"
$needsBuild = $ForceBuild -or $Clean -or (-not (Test-Path $exePath)) -or (Test-DeployFingerprintChanged -RepoRoot $repoRoot)

if ($needsBuild) {
    Write-Host "Running PyInstaller (build)..."
    py -3.12 -m PyInstaller packaging/phone_assistant.spec --noconfirm | Out-Host
    Save-DeployFingerprint -RepoRoot $repoRoot
} else {
    Write-Host "Skipping PyInstaller; syncing staged resources only."
    Sync-StagedDefaultConfig -RepoRoot $repoRoot -StagedDir $stagedDir
}

Sync-StagedModels -RepoRoot $repoRoot -StagedDir $stagedDir
Assert-StagedLayout -StagedDir $stagedDir

Write-Host "Deploy output: $stagedDir"
Write-Host "Launch staged build: $($exePath)"