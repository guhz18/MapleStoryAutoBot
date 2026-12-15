param(
    [switch]$WithLieSolver
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$pythonCmd = Get-Command python -ErrorAction SilentlyContinue
if (-not $pythonCmd) {
    Write-Host 'Python 3.10-3.12 (64-bit) was not found in PATH. Install it from https://www.python.org/ and reopen PowerShell.'
    exit 1
}
$pythonVersion = (& python -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null)
if ($LASTEXITCODE -ne 0 -or $pythonVersion -notmatch '^3\.(10|11|12)$') {
    Write-Host "Python $pythonVersion is not supported. Use Python 3.10-3.12 (the optional EasyMaple solver requires <3.13)."
    exit 1
}

$venvPython = Join-Path $root '.venv\Scripts\python.exe'
if (!(Test-Path $venvPython)) {
    Write-Host 'Creating .venv...'
    & python -m venv (Join-Path $root '.venv')
    if ($LASTEXITCODE -ne 0) { exit 1 }
}

Write-Host 'Installing runtime dependencies...'
& $venvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { exit 1 }
& $venvPython -m pip install -r (Join-Path $root 'requirements.txt')
if ($LASTEXITCODE -ne 0) { exit 1 }

if ($WithLieSolver) {
    Write-Host 'Installing PyTorch (CPU)...'
    & $venvPython -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE -ne 0) { exit 1 }
    Write-Host 'PyTorch installed. EasyMaple is not downloaded automatically because the upstream repository has no root LICENSE.'
    Write-Host 'See docs/LIE_DETECTOR.md for the optional manual checkout under third_party\easymaple.'
}

Write-Host ''
Write-Host 'Setup complete. Next steps:'
Write-Host '  1. Open the game with the settings described in docs/SETUP.md.'
Write-Host '  2. Create the nameplate template:'
Write-Host '       .\.venv\Scripts\python.exe .\tools\capture_nameplate.py'
Write-Host '  3. Check the environment:'
Write-Host '       .\.venv\Scripts\python.exe .\tools\check_setup.py'
Write-Host '  4. Start the control panel:'
Write-Host '       double-click StartBot.cmd in the repository root'
Write-Host '       (or powershell -ExecutionPolicy Bypass -File .\scripts\oneclick.ps1 for terminal-only start)'
