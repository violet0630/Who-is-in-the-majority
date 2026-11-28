$ErrorActionPreference = 'Stop'

Set-Location (Split-Path $PSScriptRoot -Parent)

$batch = 'experiments\2026-11-25-zjy-exp1-ds10-1nvictus'
$runner = 'scripts\run_exp1_positions_ds10.py'
$python = (Resolve-Path '.\.venv\Scripts\python.exe').Path

$logDir = Join-Path $batch 'launch_logs'
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
$progress = Join-Path $logDir 'ds10_scheduled_progress.log'

function Log($msg) {
    Add-Content $progress "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $msg"
}

$cfg = Get-Content (Join-Path $batch 'settings.json') -Raw | ConvertFrom-Json

$tasks = @(
    $cfg.tasks |
    Where-Object { $_.task_id -match '^g0-r[4-7]-(TH|TL|U0)$' } |
    ForEach-Object { $_.task_id } |
    Sort-Object
)

if ($tasks.Count -ne 12) {
    throw "任务清单不正确: $($tasks.Count)"
}

Log "BATCH START"

foreach ($task in $tasks) {
    if (Test-Path (Join-Path $batch 'PAUSE.REQUEST')) {
        Log "PAUSED BEFORE: $task"
        exit 0
    }
    $runDir = Join-Path (Join-Path $batch 'runs') $task

    if (Test-Path $runDir) {
        if (Test-Path (Join-Path $runDir 'result.json')) {
            Log "SKIP COMPLETED: $task"
        } else {
            Log "SKIP INCOMPLETE: $task"
        }
        continue
    }

    Log "START: $task"

    $taskLog = Join-Path $logDir "$task.scheduled.log"

    $ErrorActionPreference = 'Continue'
    & $python -B -u $runner --repo . --batch $batch --task $task --execute 2>&1 |
        Out-File -FilePath $taskLog -Encoding UTF8

    $exitCode = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'

    if ($exitCode -ne 0 -or -not (Test-Path (Join-Path $runDir 'result.json'))) {
        Log "FAILED: $task; exit=$exitCode"
        exit 1
    }

    Log "FINISHED: $task"
}

Log "BATCH COMPLETE"

