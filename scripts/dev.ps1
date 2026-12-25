param(
    [switch]$SkipInstall
)

& (Join-Path $PSScriptRoot "run.ps1") -SkipSelfCheck @PSBoundParameters