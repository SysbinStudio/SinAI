#requires -Version 5.1
<#
.SYNOPSIS
  Install SinAI into a local .venv from SysbinPyPak and write an install manifest.
.PARAMETER Dir
  Target directory (default: current directory).
.PARAMETER IndexUrl
  PEP 503 simple index URL (default: https://sysbin.top/pypak/simple).
#>
param(
    [string]$Dir = (Get-Location).Path,
    [string]$IndexUrl = 'https://sysbin.top/pypak/simple'
)
$ErrorActionPreference = 'Stop'

$dirFull = [System.IO.Path]::GetFullPath($Dir)
$venv = Join-Path $dirFull '.venv'
$manifest = Join-Path $dirFull '.sinai-install.json'

if (Test-Path -LiteralPath $manifest) {
    Write-Host "Existing SysbinPyPak install found: $manifest" -ForegroundColor Yellow
    Write-Host 'Run uninstall.ps1 first to remove it cleanly.'
    exit 1
}
if (-not (Test-Path -LiteralPath $dirFull)) {
    New-Item -ItemType Directory -Path $dirFull -Force | Out-Null
}
if (Test-Path -LiteralPath $venv) {
    Write-Host '.venv already exists without an install manifest; refusing to overwrite.' -ForegroundColor Red
    exit 1
}
function Test-PythonExe([string]$candidate) {
    if ([string]::IsNullOrWhiteSpace($candidate)) { return $false }
    if (-not (Test-Path -LiteralPath $candidate)) { return $false }
    if ($candidate -match 'WindowsApps') { return $false }
    try {
        $out = & $candidate -c 'import sys; print("PYOK")' 2>$null
        return ($LASTEXITCODE -eq 0 -and (($out -join ' ') -match 'PYOK'))
    } catch { return $false }
}

$pythonExe = ''
$pyLauncher = Get-Command py -ErrorAction SilentlyContinue
if ($pyLauncher) {
    foreach ($tag in @('-3.12', '-3.13', '-3.11', '-3.10', '-3')) {
        $resolved = & $pyLauncher.Source $tag -c 'import sys; print(sys.executable)' 2>$null
        $resolvedPath = (@($resolved) | Select-Object -Last 1)
        if ($LASTEXITCODE -eq 0 -and $resolvedPath -and (Test-PythonExe $resolvedPath.Trim())) {
            $pythonExe = $resolvedPath.Trim()
            break
        }
    }
}
if (-not $pythonExe) {
    $candidates = New-Object System.Collections.Generic.List[string]
    foreach ($v in @('312', '313', '311', '310')) {
        $candidates.Add((Join-Path $env:LOCALAPPDATA "Programs\Python\Python$v\python.exe"))
        $candidates.Add("C:\Program Files\Python$v\python.exe")
    }
    foreach ($cmd in (Get-Command python.exe -All -ErrorAction SilentlyContinue)) {
        $candidates.Add($cmd.Source)
    }
    foreach ($c in $candidates) {
        if (Test-PythonExe $c) { $pythonExe = $c; break }
    }
}
if (-not $pythonExe) {
    Write-Error 'No working Python 3.10-3.13 found. Install Python from python.org or add python.exe to PATH.'
    exit 1
}

Write-Host "Using Python: $pythonExe"
Write-Host "Creating virtual environment: $venv"
& $pythonExe -m venv $venv
if ($LASTEXITCODE -ne 0) { Write-Error 'venv creation failed.'; exit $LASTEXITCODE }

$venvPy = Join-Path $venv 'Scripts\python.exe'
Write-Host "Installing sinai from $IndexUrl"
& $venvPy -m pip install -i $IndexUrl sinai
if ($LASTEXITCODE -ne 0) {
    Write-Host 'Install failed; cleaning up .venv ...' -ForegroundColor Red
    Remove-Item -LiteralPath $venv -Recurse -Force -Confirm:$false
    exit $LASTEXITCODE
}

$info = [ordered]@{
    pkg       = 'sinai'
    mode      = 'venv'
    venv      = '.venv'
    index_url = $IndexUrl
    python    = $pythonExe
    created   = @('.venv', '.sinai-install.json')
}
$json = $info | ConvertTo-Json -Depth 4
[System.IO.File]::WriteAllText($manifest, $json, (New-Object System.Text.UTF8Encoding($false)))

Write-Host ''
Write-Host 'Installed. Use:' -ForegroundColor Green
Write-Host "  $(Join-Path $venv 'Scripts\sinai.exe') ask `"你好`""
Write-Host 'To remove everything created by this script, run uninstall.ps1 in this directory.'
