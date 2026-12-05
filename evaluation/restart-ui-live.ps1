# Scope verified: restart only this project's existing localhost app.
$ErrorActionPreference='Stop'
$agentRoot=Split-Path -Parent $PSScriptRoot
$agentListener=Get-NetTCPConnection -LocalPort 7860 -State Listen -ErrorAction SilentlyContinue
if($agentListener) {
    $agentChild=Get-CimInstance Win32_Process -Filter "ProcessId=$($agentListener.OwningProcess)"
    $agentParent=Get-CimInstance Win32_Process -Filter "ProcessId=$($agentChild.ParentProcessId)"
    if($agentParent.ExecutablePath -ne (Join-Path $agentRoot '.venv311/Scripts/python.exe') -or $agentChild.CommandLine -notmatch '-u app\.py') {throw 'APP_OWNERSHIP_MISMATCH'}
    $agentProcess=[System.Diagnostics.Process]::GetProcessById($agentChild.ProcessId)
    $agentProcess.Kill()
    if(-not $agentProcess.WaitForExit(5000)){throw 'APP_STOP_FAILED'}
}
& (Join-Path $agentRoot 'start-local.ps1')
