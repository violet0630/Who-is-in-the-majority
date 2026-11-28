#!/usr/bin/env python3
"""Resume a failed DS10 v2 trajectory by deterministic cache replay.

Place this script inside the project's scripts/ directory.
Requires existing original simulation scripts unchanged.
Never overwrites original or earlier rescue directories.
"""
import argparse
import gzip
import hashlib
import json
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import dotenv_values
from majority.artifacts import load_network, load_bank
from majority.models import Profile
from majority.llm import LLMError
import scripts.majority_study as study

BATCH = ROOT / 'experiments/2026-11-25-zjy-exp1-ds10-1nvictus'
PREPARED = ROOT / 'experiments/2026-11-20-zjy-extension-prepared'
BANK = ROOT / 'experiments/2026-11-16/01_texts_50/bank.json'
SCHEDULER = 'Majority_DS10_R4toR7'


def metrics_from(path):
    found = {}
    if not path.is_file():
        return found
    try:
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    print(f'WARN: unfinished last trajectory record at {path}', flush=True)
                    break
                if row.get('kind') == 'metrics':
                    data = row['data']
                    r = int(data['round'])
                    if r in found and found[r] != data:
                        raise RuntimeError(f'Conflicting metrics inside {path} at round {r}')
                    found[r] = data
    except (EOFError, OSError) as exc:
        # A crashed writer can leave a gzip trailer incomplete, but yielded lines are retained.
        print(f'NOTE: partial gzip ended at {path.name}: {type(exc).__name__}', flush=True)
    return found


def run_dirs(task):
    result = [BATCH / 'runs' / task, BATCH / 'rescue_live' / task]
    auto = BATCH / 'rescue_auto' / task
    result.extend(sorted(auto.glob('attempt_*/' + task)) if auto.exists() else [])
    return [p for p in result if p.is_dir()]


def build_prefix(sources):
    reference = {}
    for source in sources:
        for round_id, metric in metrics_from(source / 'trajectory.partial.jsonl.gz').items():
            if round_id in reference and reference[round_id] != metric:
                raise RuntimeError(f'REPLAY CONFLICT round {round_id}: {source}. Refusing to mix inconsistent runs.')
            reference[round_id] = metric
    k = max(reference, default=0)
    if sorted(reference) != list(range(1, k + 1)):
        raise RuntimeError(f'Incomplete reference prefix: {sorted(reference)}')
    if k > 10:
        raise RuntimeError(f'Unexpected rounds in saved results: {k}')
    return reference


def write_cache(sources, dest):
    count = 0
    unique = set()
    with dest.open('w', encoding='utf-8') as out:
        for source in sources:
            log = source / 'calls.jsonl'
            if not log.is_file():
                continue
            with log.open(encoding='utf-8') as stream:
                for line in stream:
                    try:
                        obj = json.loads(line)
                        data = obj.get('data', {})
                        if obj.get('kind') != 'llm_call' or data.get('status') not in ('ok', 'invalid_response'):
                            continue
                        if not isinstance(data.get('response'), dict):
                            raise RuntimeError(f'Missing response in {log}')
                    except json.JSONDecodeError:
                        print(f'WARN: skipped truncated final call record in {log}', flush=True)
                        continue
                    # Avoid redundant duplicate records, keep order of first observation.
                    # An 'ok' response in a later log is still a distinct record from an invalid response.
                    if line in unique:
                        continue
                    unique.add(line)
                    out.write(line if line.endswith('\n') else line + '\n')
                    count += 1
    # A new task may fail before receiving its first valid response.
    # Replaying from round 1 in a fresh recovery directory is still safe.
    return count


def load_input(task_name):
    frozen = json.loads((BATCH / 'settings.json').read_text(encoding='utf-8'))
    task = next((t for t in frozen['tasks'] if t['task_id'] == task_name), None)
    if task is None:
        raise RuntimeError(f'Unknown frozen task {task_name}')
    if frozen['settings'].get('rounds') != 10 or frozen['settings'].get('tail_rounds') != 3:
        raise RuntimeError('Frozen settings changed from 10 rounds, last 3')
    data = json.loads((PREPARED / task['prepared']).read_text(encoding='utf-8-sig'))
    return task, frozen, data


def verify_gateway():
    cfg = dotenv_values(ROOT / '.env')
    if cfg.get('DEEPSEEK_MODEL') != 'deepseek-flash':
        raise RuntimeError('DEEPSEEK_MODEL changed; stopping')
    if (cfg.get('DEEPSEEK_BASE_URL') or '').rstrip('/') != 'https://api.1nvictus.me/v1':
        raise RuntimeError('DEEPSEEK_BASE_URL changed; stopping')
    if str(cfg.get('DEEPSEEK_MAX_TOKENS') or '4096') != '4096':
        raise RuntimeError('DEEPSEEK_MAX_TOKENS changed; stopping')


def safe_once_factory(prefix):
    original_once = study.StudyChat._request_once
    def safe_once(self, prompt, payload, parse, *, temperature, context=None):
        r = int((context or {}).get('round', 0))
        if r <= prefix:
            full_context = {**(context or {}), 'thinking': 'disabled'}
            system = study.load_prompt(prompt)
            key = json.dumps([
                prompt, payload, full_context, hashlib.sha256(system.encode()).hexdigest(),
                study.canonical_model(self.config.model), temperature, self.config.max_tokens,
            ], sort_keys=True)
            if key not in self.reuse and key not in self.invalid_reuse:
                raise RuntimeError(f'CACHE MISS in verified round {r}; API BLOCKED')
        return original_once(self, prompt, payload, parse, temperature=temperature, context=context)
    return safe_once


def attempt(task_name, attempt_num):
    verify_gateway()
    sources = run_dirs(task_name)
    if not sources or not (BATCH / 'runs' / task_name / 'calls.jsonl').is_file():
        raise RuntimeError('Original calls.jsonl missing')
    reference = build_prefix(sources)
    prefix = len(reference)
    task, frozen, data = load_input(task_name)
    network = load_network(ROOT / task['network'])
    _, bank = load_bank(BANK)
    dest = BATCH / 'rescue_auto' / task_name / f'attempt_{attempt_num:03d}' / task_name
    if dest.exists():
        raise RuntimeError(f'Existing directory, refuse overwrite: {dest}')
    dest.mkdir(parents=True)
    cached = write_cache(sources, dest / 'calls.jsonl')
    print(f'ATTEMPT {attempt_num}: {task_name}, verified prefix={prefix}/10, saved responses={cached}', flush=True)

    original_once = study.StudyChat._request_once
    original_measure = study.measure
    checked = set()
    def verified_measure(record, network_arg, messages):
        computed = original_measure(record, network_arg, messages)
        r = record.round
        if r <= prefix:
            if asdict(computed) != reference[r]:
                raise RuntimeError(f'PREFIX MISMATCH round {r}; do not spend on later rounds')
            checked.add(r)
        elif checked != set(range(1, prefix + 1)):
            raise RuntimeError(f'Verified prefix incomplete: {sorted(checked)}')
        return computed

    study.StudyChat._request_once = safe_once_factory(prefix)
    study.measure = verified_measure
    try:
        result = study.run_one(
            network,
            tuple(Profile(**p) for p in data['profiles']),
            frozenset(data['positions'][task['branch']]),
            bank,
            frozen['settings'], task['group_seed'], task['branch'], dest, True,
        )
    finally:
        study.StudyChat._request_once = original_once
        study.measure = original_measure
    if len(result['metrics']) != 10 or result['tail_rounds'] != 3:
        raise RuntimeError('Result is not 10 rounds with last-3 summary')
    if checked != set(range(1, prefix + 1)):
        raise RuntimeError('Finished without validating entire prefix')
    print(f'SUCCESS: {task_name} 10/10; Q={result["summary"]["perceived_majority"]:.6f}, J={result["summary"]["feed_majority"]:.6f}', flush=True)
    print(f'RESULT: {dest / "result.json"}', flush=True)
    return dest


def continue_batch():
    # Only request the scheduler to continue if currently Ready; never start a duplicate.
    ps = (
        f'$t=Get-ScheduledTask -TaskName "{SCHEDULER}" -ErrorAction Stop; '
        f'if ($t.State -eq "Ready") {{ Start-ScheduledTask -TaskName "{SCHEDULER}" -ErrorAction Stop; Write-Output "BATCH_RESTARTED" }} '
        'elseif ($t.State -eq "Running") { Write-Output "BATCH_ALREADY_RUNNING" } '
        'else { throw "Unexpected scheduled task state: $($t.State)" }'
    )
    cmd = [str(Path('C:/Windows/System32/WindowsPowerShell/v1.0/powershell.exe')), '-NoProfile', '-NonInteractive', '-Command', ps]
    subprocess.run(cmd, check=True)


def is_retryable_llm_failure(reason):
    """Only transient API/network/server-side faults; never auth or model/config failures."""
    text = str(reason).lower()
    known = (
        'apitimeouterror', 'apiconnectionerror', 'ratelimiterror',
        'internalservererror', 'badgatewayerror', 'serviceunavailableerror',
        'bad_response_status_code', 'request failed on all available accounts',
    )
    if any(token in text for token in known):
        return True
    import re
    return bool(re.search(r'(?<!\d)(?:500|502|503|504)(?!\d)', text))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', default='g0-r5-TH')
    parser.add_argument('--max-attempts', type=int, default=5, help='Maximum new resume attempts in this command')
    parser.add_argument('--retry-seconds', type=int, default=120)
    parser.add_argument('--continue-batch', action='store_true', help='Resume original Windows scheduled task only after successful rescue')
    args = parser.parse_args()
    if args.max_attempts < 1 or args.retry_seconds < 0:
        parser.error('invalid retry settings')
    original = BATCH / 'runs' / args.task
    if (original / 'result.json').exists():
        print('ALREADY FINISHED in original runs; no API needed')
        return
    for path in run_dirs(args.task):
        if (path / 'result.json').exists():
            print(f'ALREADY FINISHED: {path / "result.json"}; no API needed')
            if args.continue_batch:
                continue_batch()
            return
    attempt_ids = [int(p.name.split('_')[-1]) for p in (BATCH / 'rescue_auto' / args.task).glob('attempt_*') if p.name.split('_')[-1].isdigit()]
    next_id = max(attempt_ids, default=0) + 1
    for i in range(args.max_attempts):
        try:
            output = attempt(args.task, next_id + i)
            if args.continue_batch:
                continue_batch()
            return
        except LLMError as exc:
            reason = str(exc)
            print(f'API FAILURE: {reason}', flush=True)
            if not is_retryable_llm_failure(reason):
                print('Non-transient LLM failure; stopping to protect experiment', flush=True)
                raise
            if i + 1 >= args.max_attempts:
                break
            cooldown = max(args.retry_seconds, 600) if any(x in reason.lower() for x in ('internalservererror', 'badgatewayerror', 'serviceunavailableerror', '502', '503', '504', 'all available accounts')) else args.retry_seconds
            print(f'Retry after {cooldown}s using all responses saved so far...', flush=True)
            time.sleep(cooldown)
        except KeyboardInterrupt:
            print('INTERRUPTED: all existing attempts remain intact')
            raise
    raise SystemExit(f'STOP: hit {args.max_attempts} retry attempts. All calls and partial trajectories preserved; no scheduled batch started.')


if __name__ == '__main__':
    main()
