param(
    [ValidateSet("Unit", "Integration", "All")]
    [string]$Type = "All"
)

$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "_staging.ps1")
$repoRoot = Get-RepoRoot -ScriptRoot $PSScriptRoot
Set-Location $repoRoot

$env:PHONE_ASSISTANT_MOCK = "1"
$env:QT_QPA_PLATFORM = "offscreen"

py -3.12 -m pip install -e ".[dev]" | Out-Host

Invoke-AsrModelFetch -RepoRoot $repoRoot

if ($Type -eq "Unit" -or $Type -eq "All") {
    Write-Host "Running unit tests (source tree)..."
    if ($Type -eq "Unit") {
        py -3.12 -m pytest tests --ignore=tests/staged
    } else {
        py -3.12 -m pytest tests --ignore=tests/staged
    }
}

if ($Type -eq "Integration" -or $Type -eq "All") {
    Write-Host "Running integration tests against staged application..."
    & (Join-Path $PSScriptRoot "deploy.ps1")
    py -3.12 -m pytest tests/staged
}