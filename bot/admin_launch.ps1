param([switch]$Check)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$tokenFile = Join-Path $PSScriptRoot 'admin_token.txt'
if (!(Test-Path $tokenFile)) {
    $bytes = New-Object byte[] 24
    [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
    [Convert]::ToBase64String($bytes).TrimEnd('=').Replace('+','-').Replace('/','_') | Set-Content -Encoding ascii $tokenFile
}
$token = (Get-Content $tokenFile -Raw).Trim()

function Test-Bridge {
    try {
        $headers = @{ 'X-Token' = $token }
        $r = Invoke-RestMethod -Uri 'http://127.0.0.1:8766/rpc' -Method Post `
            -Headers $headers -ContentType 'application/json' `
            -Body '{"cmd":"ping"}' -TimeoutSec 2
        return [bool]$r.ok
    } catch {
        return $false
    }
}

if ($Check) {
    if (Test-Bridge) { 'BRIDGE READY' } else { 'BRIDGE NOT READY' }
    exit 0
}

if (Test-Bridge) {
    'BRIDGE READY (already running)'
    exit 0
}

$pythonw = Join-Path $root '.venv\Scripts\pythonw.exe'
$bridge = Join-Path $PSScriptRoot 'admin_bridge.py'
if (!(Test-Path $pythonw)) {
    'Python environment not found. Run scripts\setup.ps1 first.'
    exit 1
}
if (!(Test-Path $bridge)) {
    'admin_bridge.py is missing.'
    exit 1
}

$argumentList = @(('"' + $bridge + '"'))
$proc = Start-Process -FilePath $pythonw -ArgumentList $argumentList -Verb RunAs -PassThru
for ($i = 0; $i -lt 40; $i++) {
    Start-Sleep -Milliseconds 500
    if (Test-Bridge) {
        "BRIDGE READY pid=$($proc.Id)"
        exit 0
    }
}
'UAC may still be waiting or was cancelled. The bridge did not become ready.'
exit 1
