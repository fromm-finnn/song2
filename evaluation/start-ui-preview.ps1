# Owned Mock fixture only; never stops SONG2 7860 or the private review tools.
$ErrorActionPreference = 'Stop'
$agentProject = Split-Path -Parent $PSScriptRoot
$agentListener = Get-NetTCPConnection -LocalPort 7870 -State Listen -ErrorAction SilentlyContinue
if ($agentListener) {
    $agentChild = Get-CimInstance Win32_Process -Filter "ProcessId=$($agentListener.OwningProcess)"
    $agentParent = Get-CimInstance Win32_Process -Filter "ProcessId=$($agentChild.ParentProcessId)"
    $agentExpected = Join-Path $agentProject '.venv311\Scripts\python.exe'
    if ($agentParent.ExecutablePath -ne $agentExpected -or $agentChild.CommandLine -notmatch '-m evaluation\.ui_preview') {
        throw 'PREVIEW_OWNERSHIP_MISMATCH'
    }
    $agentProcess = [System.Diagnostics.Process]::GetProcessById($agentChild.ProcessId)
    $agentProcess.Kill()
    if (-not $agentProcess.WaitForExit(5000)) { throw 'PREVIEW_STOP_FAILED' }
}
$agentLogs = Join-Path $agentProject 'outputs/browser-tests'
New-Item -ItemType Directory -Path $agentLogs -Force | Out-Null
Start-Process -FilePath (Join-Path $agentProject '.venv311/Scripts/python.exe') -ArgumentList @('-u','-m','evaluation.ui_preview') -WorkingDirectory $agentProject -WindowStyle Hidden -RedirectStandardOutput (Join-Path $agentLogs 'preview.stdout.log') -RedirectStandardError (Join-Path $agentLogs 'preview.stderr.log') | Out-Null
for ($agentAttempt=0; $agentAttempt -lt 30; $agentAttempt++) {
    Start-Sleep -Milliseconds 500
    if (Get-NetTCPConnection -LocalPort 7870 -State Listen -ErrorAction SilentlyContinue) {
        Write-Output 'PUBLIC_MOCK_PREVIEW_READY: http://127.0.0.1:7870/'
        return
    }
}
throw 'PREVIEW_START_FAILED'
