$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
if (!(Test-Path $python)) {
    Write-Host 'Python environment not found. Run scripts\setup.ps1 first.'
    exit 1
}
foreach ($required in @('bot\nameplate.png', 'bot\lie_detector.png', 'bot\lie_success_dialog.png')) {
    if (!(Test-Path (Join-Path $root $required))) {
        Write-Host "Missing required asset: $required"
        if ($required -like '*nameplate.png') {
            Write-Host 'Create it first: .\.venv\Scripts\python.exe .\tools\capture_nameplate.py'
        }
        exit 1
    }
}

$launcher = Join-Path $root 'bot\admin_launch.ps1'
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File $launcher
if ($LASTEXITCODE -ne 0) {
    Write-Host 'The elevated bridge did not become ready.'
    exit 1
}

$client = Join-Path $root 'bot\admin_client.py'
& $python $client run bot/run_bot.py
if ($LASTEXITCODE -ne 0) {
    Write-Host 'Could not start the bot job.'
    exit 1
}
Write-Host 'Bot job submitted. Press F9 in the game or create bot\STOP to stop it.'
