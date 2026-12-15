<#
.SYNOPSIS
    Double-click bootstrap for the Night Orchard control-room panel.

.DESCRIPTION
    StartBot.cmd calls this script.  It prepares the local Python environment
    on first use, verifies Tk is available, and launches the panel with
    pythonw so there is no console window attached to the running UI.

    StartBot.cmd -CheckOnly delegates to oneclick.ps1 -CheckOnly for a
    terminal-only environment check.
#>
param(
    [switch]$CheckOnly
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if ($CheckOnly) {
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'scripts\oneclick.ps1') -CheckOnly
    exit $LASTEXITCODE
}

$venvPython = Join-Path $root '.venv\Scripts\python.exe'
$venvPythonw = Join-Path $root '.venv\Scripts\pythonw.exe'
$needSetup = $false

if (!(Test-Path $venvPython) -or !(Test-Path $venvPythonw)) {
    $needSetup = $true
} else {
    & $venvPython -c "import tkinter" 2>$null
    if ($LASTEXITCODE -ne 0) {
        Write-Host 'This Python installation has no Tk. Install standard 64-bit Python 3.10-3.12 from python.org.'
        exit 1
    }
    & $venvPython -c "import cv2, numpy, PIL, mss" 2>$null
    if ($LASTEXITCODE -ne 0) {
        $needSetup = $true
    }
}

if ($needSetup) {
    Write-Host 'Preparing the Python environment for the control panel...'
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'scripts\setup.ps1')
    if ($LASTEXITCODE -ne 0 -or !(Test-Path $venvPython) -or !(Test-Path $venvPythonw)) {
        Write-Host 'The Python environment could not be prepared. Run scripts\setup.ps1 manually for details.'
        exit 1
    }
}

& $venvPython -c "import tkinter" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host 'This Python installation has no Tk. Install standard 64-bit Python 3.10-3.12 from python.org.'
    exit 1
}

$panel = Join-Path $root 'tools\dashboard.py'
if (!(Test-Path $panel)) {
    Write-Host 'tools\dashboard.py is missing.'
    exit 1
}

Write-Host 'Opening the Maple Auto control panel...'
Start-Process -FilePath $venvPythonw -ArgumentList ('"' + $panel + '"') -WorkingDirectory $root
exit 0
