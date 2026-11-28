#!/usr/bin/env python3
"""Fault-tolerant DS10 batch launcher for the 12 frozen g0-r4..r7 position runs.

This file is an orchestrator only. It does not alter majority/ simulation,
model settings, prepared inputs, or frozen DS10 runner. It preserves old runs,
reuses the previously installed rescue_exp1_ds10.py, and never deletes data.

The only API-bearing actions are the existing --execute command and the
rescue script's cache-first replay. A persistent attempt cap prevents infinite
retry after reboot or accidental re-launch.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / 'experiments' / '2026-11-25-zjy-exp1-ds10-1nvictus'
SCRIPTS = ROOT / 'scripts'
LOG_DIR = BATCH / 'launch_logs'
PROGRESS = LOG_DIR / 'ds10_robust_progress.log'
STATE_PATH = LOG_DIR / 'ds10_robust_state.json'
LOCK_PATH = LOG_DIR / 'ds10_robust.lock'
TASKS = tuple(f'g0-r{r}-{branch}' for r in range(4, 8) for branch in ('TH', 'TL', 'U0'))

# One original execution counts as one attempt; each rescue subprocess has
# at most 3 internal recovery attempts, all counted before launch.
MAX_API_ATTEMPTS_PER_TASK = 13
RECOVERY_ATTEMPTS_PER_CALL = 3
RETRY_GAP_SECONDS = (180, 300, 600, 900)
HEARTBEAT_SECONDS = 60
STALE_SECONDS = 35 * 60  # no new output or API log for 35 min => terminate a stalled process


def log(message: str) -> None:
    entry = f'{datetime.now():%Y-%m-%d %H:%M:%S} {message}'
    print(entry, flush=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with PROGRESS.open('a', encoding='utf-8') as stream:
        stream.write(entry + '\n')


def lock_batch():
    """Windows OS file lock: prevents simultaneous scheduled/manual controllers."""
    if os.name != 'nt':
        raise RuntimeError('This launcher is for Windows Task Scheduler only')
    import msvcrt
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    handle = LOCK_PATH.open('a+b')
    handle.seek(0, 2)
    if handle.tell() == 0:
        handle.write(b'0')
        handle.flush()
    handle.seek(0)
    try:
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        handle.close()
        raise RuntimeError('Another robust DS10 controller is already running; refusing duplicate API requests')
    return handle


def valid_result(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        return (isinstance(data.get('metrics'), list)
                and len(data['metrics']) == 10
                and data.get('tail_rounds') == 3
                and isinstance(data.get('summary'), dict)
                and all(k in data['summary'] for k in ('perceived_majority', 'feed_majority')))
    except (ValueError, OSError, AttributeError):
        return False


def completed_path(task: str) -> Path | None:
    paths = [BATCH / 'runs' / task / 'result.json',
             BATCH / 'rescue_live' / task / 'result.json']
    auto = BATCH / 'rescue_auto' / task
    if auto.is_dir():
        paths.extend(sorted(auto.glob(f'attempt_*/{task}/result.json')))
    for result in paths:
        if result.exists():
            if valid_result(result):
                return result
            raise RuntimeError(f'Existing result.json is invalid: {result}; refusing to start API calls')
    return None


def load_state() -> dict:
    if not STATE_PATH.is_file():
        return {'version': 1, 'tasks': {}}
    state = json.loads(STATE_PATH.read_text(encoding='utf-8'))
    if state.get('version') != 1 or not isinstance(state.get('tasks'), dict):
        raise RuntimeError('Incompatible existing robust state; refusing to overwrite')
    return state


def save_state(state: dict) -> None:
    temp = STATE_PATH.with_name(STATE_PATH.name + '.tmp')
    temp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(STATE_PATH)


def active_log_mtime(task: str, command_log: Path) -> float:
    stamps = []
    if command_log.exists():
        stamps.append(command_log.stat().st_mtime)
    original = BATCH / 'runs' / task / 'calls.jsonl'
    if original.exists():
        stamps.append(original.stat().st_mtime)
    live = BATCH / 'rescue_live' / task / 'calls.jsonl'
    if live.exists():
        stamps.append(live.stat().st_mtime)
    auto = BATCH / 'rescue_auto' / task
    if auto.exists():
        for log_path in auto.glob(f'attempt_*/{task}/calls.jsonl'):
            stamps.append(log_path.stat().st_mtime)
    return max(stamps, default=0)


def launch(command: list[str], task: str, label: str) -> int:
    command_log = LOG_DIR / f'ds10_{task}_process.log'
    log(f'START {label}: {task}; process log: {command_log.name}')
    started = time.monotonic()
    start_wall = time.time()
    with command_log.open('a', encoding='utf-8') as stream:
        stream.write(f'\n=== {datetime.now().isoformat(timespec="seconds")} {label} {task} ===\n')
        stream.flush()
        with subprocess.Popen(command, cwd=str(ROOT), stdout=stream,
                              stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL) as process:
            while True:
                try:
                    returncode = process.wait(timeout=HEARTBEAT_SECONDS)
                    break
                except subprocess.TimeoutExpired:
                    elapsed = int(time.monotonic() - started)
                    last_activity = max(start_wall, active_log_mtime(task, command_log))
                    idle = max(0, int(time.time() - last_activity))
                    log(f'HEARTBEAT: {task} {label} running; elapsed={elapsed}s idle={idle}s pid={process.pid}')
                    if idle > STALE_SECONDS:
                        log(f'STALL: {task} no new output/call records for {idle}s; stopping stalled process')
                        process.terminate()
                        try:
                            process.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()
                        returncode = 124
                        break
    log(f'EXIT {label}: {task}; code={returncode}; elapsed={int(time.monotonic()-started)}s')
    return returncode


def log_tail(task: str, max_bytes: int = 7000) -> str:
    path = LOG_DIR / f'ds10_{task}_process.log'
    if not path.exists():
        return ''
    with path.open('rb') as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size-max_bytes))
        return f.read().decode('utf-8', errors='replace')


def is_transient(code: int, task: str) -> bool:
    if code == 124:
        return True
    # The process log is append-only. Older failures must not affect this attempt.
    text = log_tail(task).lower()
    text = text.rsplit('\n=== ', 1)[-1]
    fatal_markers = ('prefix mismatch', 'replay conflict', 'cache miss in verified round',
                     'frozen source changed', 'runner changed',
                     'frozen settings changed', 'batch model configuration changed',
                     'missing response in', 'model changed', 'api address', 'api 地址',
                     'authenticationerror', 'permissiondeniederror', 'badrequesterror')
    if any(marker in text for marker in fatal_markers):
        return False
    transient_markers = ('apitimeouterror', 'apiconnectionerror', 'ratelimiterror',
                         'internalservererror', 'badgatewayerror', 'serviceunavailableerror',
                         'bad_response_status_code', 'request failed on all available accounts',
                         'hit 3 retry attempts', 'retry after', 'connection reset')
    import re
    return (any(marker in text for marker in transient_markers)
            or bool(re.search(r'(?<!\d)(?:500|502|503|504)(?!\d)', text)))


def pause_requested() -> bool:
    return (BATCH / 'PAUSE.REQUEST').exists()


def preflight() -> None:
    required = [BATCH / 'settings.json', BATCH / 'offline_check.json',
                SCRIPTS / 'run_exp1_positions_ds10.py',
                SCRIPTS / 'rescue_exp1_ds10.py', ROOT / '.env']
    for path in required:
        if not path.is_file():
            raise RuntimeError(f'Missing required file: {path}')
    frozen = json.loads((BATCH / 'settings.json').read_text(encoding='utf-8'))
    declared = {t['task_id'] for t in frozen['tasks']}
    missing = [t for t in TASKS if t not in declared]
    if missing:
        raise RuntimeError(f'Unexpected frozen task list, missing: {missing}')
    if frozen['settings'].get('rounds') != 10 or frozen['settings'].get('tail_rounds') != 3:
        raise RuntimeError('Frozen run configuration must be 10 rounds, tail 3')
    # Verify the same target and model as the validated earlier rescue.
    sys.path.insert(0, str(ROOT))
    from dotenv import dotenv_values
    cfg = dotenv_values(ROOT / '.env')
    if cfg.get('DEEPSEEK_MODEL') != 'deepseek-flash' or (cfg.get('DEEPSEEK_BASE_URL') or '').rstrip('/') != 'https://api.1nvictus.me/v1':
        raise RuntimeError('Model or provider changed; refuse to mix results')
    if str(cfg.get('DEEPSEEK_MAX_TOKENS') or '4096') != '4096':
        raise RuntimeError('max_tokens changed')
    log('PREFLIGHT PASS: frozen DS10 10 rounds, last 3, expected gateway, 12 target tasks')


def one_task(task: str, state: dict) -> str:
    result = completed_path(task)
    if result:
        log(f'SKIP FINISHED: {task} -> {result.relative_to(ROOT)}')
        return 'finished'

    record = state['tasks'].setdefault(task, {'reserved_attempts': 0})
    while True:
        if pause_requested():
            log(f'PAUSED BEFORE: {task}; found PAUSE.REQUEST')
            return 'paused'
        completed = completed_path(task)
        if completed:
            log(f'DONE: {task} -> {completed.relative_to(ROOT)}')
            record['status'] = 'finished'
            save_state(state)
            return 'finished'

        used = int(record.get('reserved_attempts', 0))
        if used >= MAX_API_ATTEMPTS_PER_TASK:
            log(f'DEFERRED: {task}; attempt cap reached ({used}/{MAX_API_ATTEMPTS_PER_TASK}). No more API calls for this task.')
            record['status'] = 'deferred'
            save_state(state)
            return 'deferred'

        original = BATCH / 'runs' / task
        if not original.exists():
            cmd = [sys.executable, '-B', '-u', str(SCRIPTS / 'run_exp1_positions_ds10.py'),
                   '--repo', '.', '--batch', 'experiments/2026-11-25-zjy-exp1-ds10-1nvictus', '--task', task, '--execute']
            label = 'fresh'
            budget = 1
        else:
            calls = original / 'calls.jsonl'
            if not calls.is_file():
                raise RuntimeError(f'Incomplete original task without calls log: {task}. Not deleting it.')
            # An empty calls log can happen when the API fails before its first successful call.
            # Recovery replays into a new directory instead of overwriting the original.
            budget = min(RECOVERY_ATTEMPTS_PER_CALL, MAX_API_ATTEMPTS_PER_TASK - used)
            cmd = [sys.executable, '-B', '-u', str(SCRIPTS / 'rescue_exp1_ds10.py'),
                   '--task', task, '--max-attempts', str(budget), '--retry-seconds', '180']
            label = 'cache-rescue'

        # Reserve before process launch so restarting the scheduled task does
        # not reset attempt caps. This is conservative after unexpected crashes.
        record['reserved_attempts'] = used + budget
        record['status'] = 'running'
        record['last_start'] = datetime.now().isoformat(timespec='seconds')
        save_state(state)

        code = launch(cmd, task, label)
        completed = completed_path(task)
        if completed:
            log(f'DONE: {task} -> {completed.relative_to(ROOT)}')
            record['status'] = 'finished'
            save_state(state)
            return 'finished'
        if code == 0:
            raise RuntimeError(f'{task}: process exited successfully without a valid result.json')
        if not is_transient(code, task):
            raise RuntimeError(f'{task}: non-transient execution failure; see ds10_{task}_process.log')

        used = int(record['reserved_attempts'])
        record['status'] = 'transient_failure'
        record['last_error'] = f'{label} returned {code}'
        save_state(state)
        if used >= MAX_API_ATTEMPTS_PER_TASK:
            continue
        delay = RETRY_GAP_SECONDS[min(max(0, used-1)//3, len(RETRY_GAP_SECONDS)-1)]
        log(f'RETRY_SCHEDULED: {task}; next cache-rescue after {delay}s; reserved_attempts={used}/{MAX_API_ATTEMPTS_PER_TASK}')
        for _ in range(delay // 10):
            if pause_requested():
                log('PAUSED DURING BACKOFF')
                return 'paused'
            time.sleep(10)
        time.sleep(delay % 10)


def main() -> int:
    hold = lock_batch()
    try:
        preflight()
        state = load_state()
        log('BATCH START: 12 frozen runs g0-r4..r7 x TH/TL/U0; original sources unchanged')
        results = {}
        for task in TASKS:
            try:
                outcome = one_task(task, state)
            except Exception as error:
                log(f'FATAL: {task}: {type(error).__name__}: {error}')
                raise
            results[task] = outcome
            if outcome == 'paused':
                log('BATCH PAUSED by PAUSE.REQUEST; do not automatically launch more tasks')
                return 0
        done = sum(v == 'finished' for v in results.values())
        pending = [k for k, v in results.items() if v != 'finished']
        log(f'BATCH END: completed={done}/12; deferred={pending}')
        return 0 if not pending else 2
    finally:
        hold.close()


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        log('INTERRUPTED: all original/rescue logs preserved; run this launcher later to resume')
        sys.exit(130)
    except Exception:
        log('FATAL TRACEBACK:\n' + traceback.format_exc())
        sys.exit(1)
