param(
    [switch]$SkipInstall,
    [switch]$Mock
)

& (Join-Path $PSScriptRoot "run.ps1") @PSBoundParameters