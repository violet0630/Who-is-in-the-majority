# Install mode (manual):  powershell -ExecutionPolicy Bypass -File .\scripts\setup_ds10_robust.ps1
# Run mode (Windows Task Scheduler): ... -File ...\setup_ds10_robust.ps1 -Run
# Only the task launcher changes; experiment, frozen runner and source hashes stay untouched.
param([switch] $Run)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$batch = Join-Path $root 'experiments\2026-11-25-zjy-exp1-ds10-1nvictus'
$name = 'Majority_DS10_R4toR7'
$progressDir = Join-Path $batch 'launch_logs'
New-Item -ItemType Directory -Force -Path $progressDir | Out-Null

if ($Run) {
    Set-Location -LiteralPath $root
    $python = Join-Path $root '.venv\Scripts\python.exe'
    $runner = Join-Path $PSScriptRoot 'run_ds10_robust.py'
    $outputLog = Join-Path $progressDir 'ds10_robust_launcher.log'
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw "Python missing: $python" }
    if (-not (Test-Path -LiteralPath $runner -PathType Leaf)) { throw "Runner missing: $runner" }
    & $python -B -u $runner >> $outputLog 2>&1
    exit $LASTEXITCODE
}

Write-Host 'INSTALL: Robust DS10 batch scheduler (12 tasks)' -ForegroundColor Cyan
$mustExist = @(
    (Join-Path $PSScriptRoot 'run_ds10_robust.py'),
    (Join-Path $PSScriptRoot 'rescue_exp1_ds10.py'),
    (Join-Path $PSScriptRoot 'run_exp1_positions_ds10.py'),
    (Join-Path $root '.venv\Scripts\python.exe'),
    (Join-Path $batch 'settings.json')
)
foreach ($p in $mustExist) {
    if (-not (Test-Path -LiteralPath $p -PathType Leaf)) { throw "Required file missing: $p" }
}

$task = Get-ScheduledTask -TaskName $name -ErrorAction Stop
if ($task.State -eq 'Running') {
    throw 'The scheduled task is already Running. Not interrupting an active experiment.'
}
# Check for manually running jobs too. Never kill an experiment in progress.
$active = @(Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" -ErrorAction SilentlyContinue | Where-Object {
    $_.CommandLine -match 'run_exp1_positions_ds10|rescue_exp1_ds10|run_ds10_robust'
})
if ($active.Count -gt 0) {
    $ids = ($active | ForEach-Object { $_.ProcessId }) -join ', '
    throw "Python experiment process(es) active: $ids. Refusing to interrupt or duplicate API calls."
}

# Preserve previous Task Scheduler definition for rollback (contains no API key).
$backup = Join-Path $progressDir ('scheduler_before_robust_' + (Get-Date -Format 'yyyyMMdd_HHmmss') + '.xml')
Export-ScheduledTask -TaskName $name | Set-Content -LiteralPath $backup -Encoding UTF8
Write-Host "Existing scheduler definition backed up: $backup"

# Stop the queued task request, if any. The running state was checked above.
if ($task.State -eq 'Queued') {
    Stop-ScheduledTask -TaskName $name -ErrorAction Stop
    Start-Sleep -Seconds 2
}
$task = Get-ScheduledTask -TaskName $name -ErrorAction Stop
if ($task.State -eq 'Running') { throw 'Task started meanwhile; refusing to modify a running task' }

$psExe = Join-Path $env:WINDIR 'System32\WindowsPowerShell\v1.0\powershell.exe'
if (-not (Test-Path -LiteralPath $psExe -PathType Leaf)) { throw "PowerShell missing: $psExe" }
$arg = '-NoProfile -NonInteractive -ExecutionPolicy Bypass -WindowStyle Hidden -File "' + $PSCommandPath + '" -Run'
$action = New-ScheduledTaskAction -Execute $psExe -Argument $arg -WorkingDirectory $root

$settings = $task.Settings
$settings.DisallowStartIfOnBatteries = $false
$settings.StopIfGoingOnBatteries = $false
$settings.MultipleInstances = 'IgnoreNew'
$settings.RunOnlyIfIdle = $false
$settings.RunOnlyIfNetworkAvailable = $false
$settings.ExecutionTimeLimit = "PT0S"
# Keep the existing principal, triggers, and other task settings.
Set-ScheduledTask -TaskName $name -Action $action -Settings $settings -ErrorAction Stop | Out-Null

# AC and DC: disable automatic sleep/hibernation while the machine is on.
# Does not override critical battery protection, manual sleep, or closing the lid.
$powerChanges = @(
    @('standby-timeout-ac', '0'),
    @('standby-timeout-dc', '0'),
    @('hibernate-timeout-ac', '0'),
    @('hibernate-timeout-dc', '0')
)
foreach ($entry in $powerChanges) {
    & "$env:WINDIR\System32\powercfg.exe" /change $entry[0] $entry[1]
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Could not apply powercfg /change $($entry[0]) $($entry[1]); check Windows power settings."
    }
}

$updated = Get-ScheduledTask -TaskName $name -ErrorAction Stop
Write-Host ('Power settings: DisallowStartIfOnBatteries=' + $updated.Settings.DisallowStartIfOnBatteries +
            ', StopIfGoingOnBatteries=' + $updated.Settings.StopIfGoingOnBatteries)
if ($updated.Settings.DisallowStartIfOnBatteries -or $updated.Settings.StopIfGoingOnBatteries) {
    throw 'Task Scheduler battery setting did not take effect; refusing to claim success'
}

# The old Queued request was cancelled; start exactly once, now using the robust action.
if ($updated.State -eq 'Ready') {
    Start-ScheduledTask -TaskName $name -ErrorAction Stop
} elseif ($updated.State -eq 'Running') {
    Write-Host 'Task already Running; no duplicate launch.'
} else {
    Write-Warning "Unexpected state $($updated.State): not launching twice. Inspect status."
}
Start-Sleep -Seconds 5
Get-ScheduledTask -TaskName $name | Select-Object TaskName, State
Write-Host 'Log: ' (Join-Path $progressDir 'ds10_robust_progress.log')
Write-Host 'Leave the laptop powered on with the lid open and network connected. Low battery may still force shutdown.'
