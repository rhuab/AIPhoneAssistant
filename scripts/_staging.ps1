$ErrorActionPreference = "Stop"

function Get-RepoRoot {
    param([string]$ScriptRoot)
    return (Resolve-Path (Join-Path $ScriptRoot "..")).Path
}

function Get-StagedDir {
    param([string]$RepoRoot)
    return Join-Path $RepoRoot "dist\phone-assistant"
}

function Get-DeployFingerprintPath {
    param([string]$RepoRoot)
    return Join-Path $RepoRoot "build\deploy-fingerprint.txt"
}

function Get-DeployFingerprint {
    param([string]$RepoRoot)
    $paths = @(
        (Join-Path $RepoRoot "packaging\phone_assistant.spec"),
        (Join-Path $RepoRoot "pyproject.toml"),
        (Join-Path $RepoRoot "config\default.yaml")
    )
    $parts = New-Object System.Collections.Generic.List[string]
    foreach ($path in $paths) {
        if (-not (Test-Path $path)) {
            $parts.Add("missing:$path")
            continue
        }
        $hash = (Get-FileHash -Algorithm SHA256 -Path $path).Hash
        $parts.Add("$path=$hash")
    }
    return ($parts -join "`n")
}

function Test-DeployFingerprintChanged {
    param([string]$RepoRoot)
    $fingerprintPath = Get-DeployFingerprintPath -RepoRoot $RepoRoot
    $current = Get-DeployFingerprint -RepoRoot $RepoRoot
    if (-not (Test-Path $fingerprintPath)) {
        return $true
    }
    $previous = (Get-Content -Path $fingerprintPath -Raw).TrimEnd()
    return $previous -ne $current
}

function Save-DeployFingerprint {
    param([string]$RepoRoot)
    $fingerprintPath = Get-DeployFingerprintPath -RepoRoot $RepoRoot
    $dir = Split-Path $fingerprintPath -Parent
    if (-not (Test-Path $dir)) {
        New-Item -ItemType Directory -Path $dir | Out-Null
    }
    Get-DeployFingerprint -RepoRoot $RepoRoot | Set-Content -Path $fingerprintPath -Encoding UTF8
}

function Invoke-AsrModelFetch {
    param([string]$RepoRoot)
    Write-Host "Ensuring local ASR model is present..."
    py -3.12 (Join-Path $RepoRoot "scripts\fetch_asr_model.py")
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to download the local ASR model."
    }
}

function Sync-StagedModels {
    param(
        [string]$RepoRoot,
        [string]$StagedDir
    )
    $srcModels = Join-Path $RepoRoot "models"
    $dstModels = Join-Path $StagedDir "models"
    if (Test-Path $dstModels) {
        Remove-Item -Recurse -Force $dstModels
    }
    Copy-Item -Path $srcModels -Destination $dstModels -Recurse
}

function Sync-StagedDefaultConfig {
    param(
        [string]$RepoRoot,
        [string]$StagedDir
    )
    $src = Join-Path $RepoRoot "config\default.yaml"
    $dstInternal = Join-Path $StagedDir "_internal\config\default.yaml"
    if (Test-Path $dstInternal) {
        Copy-Item -Path $src -Destination $dstInternal -Force
    }
}

function Assert-StagedLayout {
    param([string]$StagedDir)
    $required = @(
        (Join-Path $StagedDir "phone-assistant.exe"),
        (Join-Path $StagedDir "models\large-v3-turbo\model.bin"),
        (Join-Path $StagedDir "_internal\config\default.yaml"),
        (Join-Path $StagedDir "_internal\PySide6\plugins\platforms\qwindows.dll"),
        (Join-Path $StagedDir "_internal\PySide6\Qt6Core.dll"),
        (Join-Path $StagedDir "_internal\vcruntime140.dll")
    )
    foreach ($path in $required) {
        if (-not (Test-Path $path)) {
            throw "Staged layout incomplete. Missing: $path"
        }
    }
    $nvidiaBins = Get-ChildItem -Path (Join-Path $StagedDir "_internal\nvidia") -Recurse -Filter "*.dll" -ErrorAction SilentlyContinue
    if (-not $nvidiaBins -or $nvidiaBins.Count -lt 1) {
        Write-Warning "No NVIDIA CUDA DLLs under _internal\nvidia. Local GPU ASR may fail in the staged build until optional [asr] NVIDIA wheels are installed before deploy."
    }
}