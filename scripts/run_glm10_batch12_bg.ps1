
$ErrorActionPreference = 'Stop'

$batch = 'experiments\2026-11-24-zjy-exp1-glm10-r2'
$runner = 'scripts\run_exp1_positions_glm10.py'
$python = (Resolve-Path '.\.venv\Scripts\python.exe').Path

$logDir = Join-Path $batch 'launch_logs'
New-Item -ItemType Directory -Path $logDir -Force | Out-Null

$progress = Join-Path $logDir 'batch12_v2_progress.log'

# 直接从冻结任务清单中提取12条
$cfg = Get-Content (Join-Path $batch 'settings.json') -Raw | ConvertFrom-Json

$tasks = @(
    $cfg.tasks |
    Where-Object { $_.task_id -match '^g0-r[4-7]-(TH|TL|U0)$' } |
    ForEach-Object { $_.task_id } |
    Sort-Object
)

if ($tasks.Count -ne 12) {
    throw "任务数量错误：应为12，实际为 $($tasks.Count)"
}

Add-Content $progress "$(Get-Date) BATCH START: 12 tasks"

foreach ($task in $tasks) {
    $runDir = Join-Path (Join-Path $batch 'runs') $task

    if (Test-Path $runDir) {
        if (Test-Path (Join-Path $runDir 'result.json')) {
            Add-Content $progress "$(Get-Date) SKIP COMPLETED: $task"
            continue
        }

        Add-Content $progress "$(Get-Date) STOP INCOMPLETE: $task"
        exit 2
    }

    Add-Content $progress "$(Get-Date) START: $task"

    $p = Start-Process -FilePath $python `
        -ArgumentList @('-B','-u',$runner,'--repo','.','--batch',$batch,'--task',$task,'--execute') `
        -WorkingDirectory (Get-Location).Path `
        -RedirectStandardOutput (Join-Path $logDir "$task.out.log") `
        -RedirectStandardError (Join-Path $logDir "$task.err.log") `
        -PassThru -Wait

    if ($p.ExitCode -ne 0 -or
        -not (Test-Path (Join-Path $runDir 'result.json'))) {
        Add-Content $progress "$(Get-Date) FAILED: $task"
        exit 1
    }

    Add-Content $progress "$(Get-Date) FINISHED: $task"
}

Add-Content $progress "$(Get-Date) BATCH COMPLETE"
