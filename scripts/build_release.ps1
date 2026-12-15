$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
if (!(Test-Path $python)) {
    $python = 'python'
}
& $python (Join-Path $root 'scripts\build_release.py') @args
exit $LASTEXITCODE
