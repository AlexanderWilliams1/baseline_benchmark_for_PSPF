[CmdletBinding()]
param(
    [switch]$Preflight,
    [ValidateSet("grnboost2", "genelink", "pmf_grn", "all")]
    [string]$Method,
    [switch]$Smoke,
    [string]$Config = "config/baseline_config.local.json"
)

$ErrorActionPreference = "Stop"
$projectRoot = (Resolve-Path -LiteralPath $PSScriptRoot).Path
$configPath = (Resolve-Path -LiteralPath (Join-Path $projectRoot $Config)).Path
$python = [string]$env:WU_BASELINE_PYTHON
if ([string]::IsNullOrWhiteSpace($python)) {
    throw "WU_BASELINE_PYTHON is required; configuration variables are intentionally not inferred."
}
if (-not (Test-Path -LiteralPath $python)) {
    throw "WU_BASELINE_PYTHON does not point to an executable: $python"
}
$env:PYTHONPATH = "$projectRoot;$($env:PYTHONPATH)"
$runtimeRoot = Join-Path $projectRoot ".runtime"
New-Item -ItemType Directory -Force -Path $runtimeRoot | Out-Null
$env:NUMBA_CACHE_DIR = Join-Path $runtimeRoot "numba_cache"
$env:TEMP = Join-Path $runtimeRoot "temp"
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:NUMBA_CACHE_DIR | Out-Null
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null

$selected = 0
if ($Preflight) { $selected++ }
if ($Smoke) { $selected++ }
if (-not [string]::IsNullOrWhiteSpace($Method)) { $selected++ }
if ($selected -ne 1) {
    throw "Select exactly one of -Preflight, -Smoke, or -Method."
}

$exitCode = 1
Push-Location $projectRoot
try {
    if ($Preflight) {
        & $python -m grn_baselines.cli --config $configPath --preflight
    } elseif ($Smoke) {
        & $python -m grn_baselines.cli --config $configPath --smoke
    } else {
        & $python -m grn_baselines.cli --config $configPath --method $Method
    }
    $exitCode = $LASTEXITCODE
} finally {
    Pop-Location
    if ($exitCode -eq 0 -and (Test-Path -LiteralPath $runtimeRoot)) {
        Remove-Item -LiteralPath $runtimeRoot -Recurse -Force
    }
}
exit $exitCode
