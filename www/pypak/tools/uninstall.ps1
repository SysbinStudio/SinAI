#requires -Version 5.1
<#
.SYNOPSIS
  Remove the environment and files created by install.ps1, strictly by its manifest.
.PARAMETER Dir
  Target directory (default: current directory).
#>
param(
    [string]$Dir = (Get-Location).Path
)
$ErrorActionPreference = 'Stop'

$dirFull = [System.IO.Path]::GetFullPath($Dir)
$manifest = Join-Path $dirFull '.sinai-install.json'

if (-not (Test-Path -LiteralPath $manifest)) {
    Write-Host "No install manifest found at $manifest" -ForegroundColor Yellow
    Write-Host 'If you installed manually with pip, remove it with:'
    Write-Host '  python -m pip uninstall -y sinai numpy'
    exit 0
}

$info = Get-Content -LiteralPath $manifest -Raw -Encoding UTF8 | ConvertFrom-Json
$removed = New-Object System.Collections.Generic.List[string]
$sep = [System.IO.Path]::DirectorySeparatorChar

if ($info.mode -eq 'venv') {
    $venvName = [string]$info.venv
    if ($venvName -ne '.venv') {
        throw "Unexpected venv path in manifest: $venvName"
    }
    $venv = [System.IO.Path]::GetFullPath((Join-Path $dirFull $venvName))
    if ($venv -ne (Join-Path $dirFull '.venv')) {
        throw 'Refusing to remove path outside install directory.'
    }
    if (Test-Path -LiteralPath $venv) {
        Remove-Item -LiteralPath $venv -Recurse -Force -Confirm:$false
        $removed.Add($venvName)
    }
}

foreach ($rel in @($info.created)) {
    if ($rel -eq '.venv' -or $rel -eq '.sinai-install.json') { continue }
    $target = [System.IO.Path]::GetFullPath((Join-Path $dirFull ([string]$rel)))
    if (-not $target.StartsWith($dirFull + $sep)) {
        throw "Refusing to remove path outside install directory: $target"
    }
    if (Test-Path -LiteralPath $target) {
        Remove-Item -LiteralPath $target -Recurse -Force -Confirm:$false
        $removed.Add([string]$rel)
    }
}

Remove-Item -LiteralPath $manifest -Force -Confirm:$false
$removed.Add('.sinai-install.json')

Write-Host ('Removed: ' + ($removed -join ', ')) -ForegroundColor Green
Write-Host 'User data under checkpoints/ and data/ was left untouched.'
