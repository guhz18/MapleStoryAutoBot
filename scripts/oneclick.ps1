<#
.SYNOPSIS
    Terminal-only one-click starter for MapleStoryAutoBot.

.DESCRIPTION
    Run this script directly when you want a terminal-only start without the
    Night Orchard control panel.  StartBot.cmd opens the control panel instead.
    This script bootstraps the local Python environment and nameplate template
    when needed, checks the game environment, obtains the administrator bridge
    and starts bot/run_bot.py.

    Use -CheckOnly to perform the read-only checks without requesting UAC or
    starting a bot job.
#>
param(
    [switch]$CheckOnly
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Write-Step([string]$Message) {
    Write-Host ''
    Write-Host "== $Message ==" -ForegroundColor Cyan
}

function Fail([string]$Message) {
    Write-Host ''
    Write-Host "[ERROR] $Message" -ForegroundColor Red
    exit 1
}

$requiredFiles = @(
    'bot\run_bot.py',
    'bot\admin_launch.ps1',
    'bot\admin_client.py',
    'bot\lie_detector.png',
    'bot\lie_success_dialog.png',
    'tools\capture_nameplate.py',
    'tools\check_setup.py'
)
foreach ($rel in $requiredFiles) {
    if (!(Test-Path (Join-Path $root $rel))) {
        Fail "Required repository file is missing: $rel"
    }
}

$venvPython = Join-Path $root '.venv\Scripts\python.exe'
if (!(Test-Path $venvPython)) {
    if ($CheckOnly) {
        Fail 'Python environment not found. Run .\scripts\setup.ps1 first.'
    }
    Write-Step 'First run: creating .venv and installing dependencies'
    Write-Host 'This needs internet access and may take a few minutes.'
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'scripts\setup.ps1')
    if ($LASTEXITCODE -ne 0 -or !(Test-Path $venvPython)) {
        Fail 'First-time setup failed. Fix the error above and run .\scripts\oneclick.ps1 again.'
    }
}

$nameplate = Join-Path $root 'bot\nameplate.png'
if (!(Test-Path $nameplate)) {
    if ($CheckOnly) {
        Fail 'Nameplate template is missing. Run .\.venv\Scripts\python.exe .\tools\capture_nameplate.py with the game open.'
    }
    Write-Step 'Creating the character nameplate template (one-time setup)'
    Write-Host 'Keep the game open and visible. Select only the character name text.'
    & $venvPython (Join-Path $root 'tools\capture_nameplate.py')
    if ($LASTEXITCODE -ne 0 -or !(Test-Path $nameplate)) {
        Fail 'Nameplate capture was cancelled or failed. Run .\scripts\oneclick.ps1 again when the game is ready.'
    }
}

Write-Step 'Checking dependencies, templates and game window'
& $venvPython (Join-Path $root 'tools\check_setup.py')
if ($LASTEXITCODE -ne 0) {
    Fail 'The environment is not ready. Fix the failed checks above and try again.'
}

if ($CheckOnly) {
    Write-Host ''
    Write-Host 'Check-only mode: environment is ready. UAC bridge and bot were not started.' -ForegroundColor Green
    exit 0
}

Write-Step 'Starting or checking the administrator bridge'
Write-Host 'A UAC prompt may appear. Approve it so the bot can send input to the elevated game client.'
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'bot\admin_launch.ps1')
if ($LASTEXITCODE -ne 0) {
    Fail 'The administrator bridge did not become ready. If an older MapleStoryAutoBot bridge already uses port 8766, close it or use that checkout.'
}

Write-Step 'Checking for a running bot job'
$listText = & $venvPython (Join-Path $root 'bot\admin_client.py') list 2>&1 | Out-String
if ($LASTEXITCODE -ne 0) {
    Fail 'Could not query the administrator bridge.'
}
try {
    $list = $listText | ConvertFrom-Json
} catch {
    Fail "Could not parse the administrator bridge response: $($_.Exception.Message)"
}
if (-not $list.ok) {
    Fail "Administrator bridge reported an error: $($list.error)"
}
$runningBots = @($list.jobs | Where-Object { $_.running -eq $true -and $_.script -eq 'bot/run_bot.py' })
if ($runningBots.Count -gt 0) {
    $first = $runningBots[0]
    Write-Host "The bot is already running (job $($first.id)). Not starting a duplicate." -ForegroundColor Yellow
    Write-Host "Log: $($first.log)"
    Start-Sleep -Seconds 2
    exit 0
}

Write-Step 'Starting the bot'
$runText = & $venvPython (Join-Path $root 'bot\admin_client.py') run bot/run_bot.py 2>&1 | Out-String
if ($LASTEXITCODE -ne 0) {
    Write-Host $runText
    Fail 'Could not request the bot job from the administrator bridge.'
}
try {
    $started = $runText | ConvertFrom-Json
} catch {
    Write-Host $runText
    Fail "Could not parse the job submission response: $($_.Exception.Message)"
}
if (-not $started.ok) {
    Write-Host $runText
    Fail "The administrator bridge rejected the job: $($started.error)"
}
$jobId = [int]$started.id

Start-Sleep -Milliseconds 2500
$verifyText = & $venvPython (Join-Path $root 'bot\admin_client.py') list 2>&1 | Out-String
if ($LASTEXITCODE -ne 0) {
    Write-Host $runText
    Fail "The job was submitted as #$jobId but its status could not be verified."
}
try {
    $verify = $verifyText | ConvertFrom-Json
} catch {
    Write-Host $runText
    Fail "Could not parse the bridge job list: $($_.Exception.Message)"
}
$job = @($verify.jobs | Where-Object { $_.id -eq $jobId }) | Select-Object -First 1
if ($null -eq $job -or -not $job.running) {
    Write-Host $runText
    if ($null -ne $job) {
        Write-Host "Job $jobId exited immediately (exit code $($job.exit_code))." -ForegroundColor Red
        Write-Host "Log: $($job.log)" -ForegroundColor Red
    }
    Fail 'The bot stopped right after launch. Check the log above.'
}

Write-Host ''
Write-Host "Bot job $jobId is running." -ForegroundColor Green
Write-Host "Log: $($started.log)"
Write-Host 'Stop with F9 inside the game, or create bot\STOP in the repository.'
Start-Sleep -Seconds 3
exit 0
