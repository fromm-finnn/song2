# Start a detached local server so ending an agent terminal does not stop it.
# No API requests are made by this launcher; app.py reads the existing .env.
param([ValidateRange(1024, 65535)][int]$Port = 7860)
$ErrorActionPreference = 'Stop'
$agentRoot = $PSScriptRoot
$agentPython = Join-Path $agentRoot '.venv311\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $agentPython -PathType Leaf)) {
    throw 'Project Python environment .venv311 was not found.'
}
if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
    Write-Output "Port $Port is already in use. No second server was started."
    return
}
$agentLogDir = Join-Path $agentRoot 'outputs\logs'
New-Item -ItemType Directory -Path $agentLogDir -Force | Out-Null
$agentStamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
$agentOut = Join-Path $agentLogDir "$agentStamp.stdout.log"
$agentErr = Join-Path $agentLogDir "$agentStamp.stderr.log"
$agentOldPort = $env:PORT
$agentOldHost = $env:HOST
try {
    $env:PORT = "$Port"
    $env:HOST = '127.0.0.1'
    $agentProcess = Start-Process -FilePath $agentPython -ArgumentList @('-u', 'app.py') `
        -WorkingDirectory $agentRoot -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput $agentOut -RedirectStandardError $agentErr
} finally {
    $env:PORT = $agentOldPort
    $env:HOST = $agentOldHost
}
for ($agentAttempt = 0; $agentAttempt -lt 40; $agentAttempt++) {
    Start-Sleep -Milliseconds 500
    if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
        Write-Output "Local server started: http://127.0.0.1:$Port/ (launcher PID $($agentProcess.Id))"
        Write-Output "Logs: $agentLogDir"
        return
    }
    if ($agentProcess.HasExited) { break }
}
throw "Server did not become ready. Check $agentErr. No API request was sent by the launcher."
