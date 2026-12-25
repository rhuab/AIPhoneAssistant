param(
    [switch]$Clean,
    [switch]$ForceBuild
)

& (Join-Path $PSScriptRoot "deploy.ps1") @PSBoundParameters