"""Run all new v2 extension variables with a fixed 36-observer cohort."""

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path
from random import Random

import numpy as np

from majority.artifacts import load_network, save_artifact
from majority.models import Profile
from majority.llm import load_settings, open_client
from majority.network import network_statistics
from scripts.ext_common import (
    V2_SETTINGS, frozen_input_hashes, load_frozen_group, runner_sha256,
    paired_condition_inference, tail_rows_v2, unpaired_condition_inference,
    matches_frozen_hash, verify_frozen_inputs, write_archive_manifest, write_json,
)
from scripts.majority_study import (
    active_bank, draw_profiles, load_bank, make_network, network_config,
    run_one, save_json, select_positions,
)

PROJECT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT / "experiments/2026-11-23-gxy-v2-newvars"
OBSERVER_COUNT = 36
BASE = {**V2_SETTINGS, "alpha": 0.05, "beta": 10, "observer_count": OBSERVER_COUNT,
        "llm_workers": 2}

CONDITIONS = {}
def add_family(prefix, family, levels):
    for key, changes in levels:
        CONDITIONS[f"{prefix}{key}"] = {"family": family, **changes}

add_family("G", "gamma", [("0", {"gamma": 0.0}), ("05", {"gamma": .5}), ("1", {"gamma": 1.0}), ("2", {"gamma": 2.0})])
add_family("SO", "s_out", [("0", {"s_out": 0.0}), ("02", {"s_out": .2}), ("05", {"s_out": .5}), ("08", {"s_out": .8})])
add_family("D", "mean_degree", [("6", {"mean_degree": 6}), ("9", {"mean_degree": 9}), ("12", {"mean_degree": 12}), ("18", {"mean_degree": 18})])
add_family("W", "window", [("1", {"window": 1}), ("2", {"window": 2}), ("3", {"window": 3}), ("4", {"window": 4})])
add_family("R", "read_limit", [("3", {"read_limit": 3}), ("5", {"read_limit": 5}), ("11", {"read_limit": 11}), ("20", {"read_limit": 20})])
add_family("MC", "max_comments", [("1", {"max_comments": 1}), ("2", {"max_comments": 2}), ("3", {"max_comments": 3}), ("5", {"max_comments": 5})])
add_family("SH", "comment_share", [("19", {"comment_alpha": 1.0, "comment_beta": 9.0}), ("28", {"comment_alpha": 2.0, "comment_beta": 8.0}), ("37", {"comment_alpha": 3.0, "comment_beta": 7.0}), ("55", {"comment_alpha": 5.0, "comment_beta": 5.0})])
add_family("SF", "strong_fraction", [("25", {"strong_fraction": .25}), ("50", {"strong_fraction": .5}), ("75", {"strong_fraction": .75}), ("100", {"strong_fraction": 1.0})])
add_family("CF", "cross_fan_comments", [("0", {"cross_fan_comments": False}), ("1", {"cross_fan_comments": True})])
add_family("CM", "community_fractions", [
    ("BASE", {"community_fractions": [.15,.20,.25,.40]}),
    ("UNIFORM", {"community_fractions": [.25,.25,.25,.25]}),
    ("GRAD", {"community_fractions": [.10,.20,.30,.40]}),
    ("EXTREME", {"community_fractions": [.05,.15,.30,.50]}),
])

NETWORK_FAMILIES = {"s_out", "mean_degree", "community_fractions"}
PROFILE_FAMILIES = {"strong_fraction"}
METRICS = ("perceived_majority", "feed_majority", "public_conformity", "opponent_silence")

# Existing seeds were based on this exact ordering. Append reference conditions
# only after capturing it; adding a condition must not change archived inputs.
LEGACY_INDEX = {name: i for i, name in enumerate(sorted(CONDITIONS))}
CONDITIONS["SOBASE"] = {"family": "s_out", "s_out": .35}
FAMILY_BASELINES = {
    "gamma": "G1", "s_out": "SOBASE", "mean_degree": "D12",
    "window": "W2", "read_limit": "R11", "max_comments": "MC3",
    "comment_share": "SH19", "strong_fraction": "SF50",
    "cross_fan_comments": "CF1", "community_fractions": "CMBASE",
}

def settings_for(name):
    settings = {**BASE}
    settings.update({k:v for k,v in CONDITIONS[name].items() if k not in ("family",)})
    return settings

def digest(value):
    def encode(item):
        if isinstance(item, (set, frozenset)):
            return sorted(item)
        return asdict(item)
    data = json.dumps(value, default=encode, sort_keys=True, ensure_ascii=False,
                      allow_nan=False).encode('utf-8')
    return hashlib.sha256(data).hexdigest()


def strength_profiles(profiles, fraction, seed):
    """Nested strength assignment; .5 reproduces the frozen profile exactly."""
    rng = Random(seed)
    strong = [i for i, profile in enumerate(profiles) if profile.strength == .8]
    weak = [i for i, profile in enumerate(profiles) if profile.strength == .4]
    rng.shuffle(strong)
    rng.shuffle(weak)
    selected = set((strong + weak)[:round(len(profiles) * fraction)])
    return tuple(replace(profile, strength=.8 if i in selected else .4)
                 for i, profile in enumerate(profiles))


def prepare():
    """Seal corrected input identities while retaining the original protocol."""
    original = json.loads((OUTPUT / 'protocol.json').read_text(encoding='utf-8'))
    verify_frozen_inputs(original)
    settings = settings_for('SOBASE')
    for graph in range(3):
        network_path = OUTPUT / 'inputs' / f'SOBASE-network-{graph}.json'
        if not network_path.exists():
            seed = 71000 + graph
            network = make_network(1000, settings, seed)
            save_artifact(network_path, 'network', {
                'seed': seed, 'config': network_config(1000, settings),
                'network': network, 'statistics': network_statistics(network)})
        network = load_network(network_path)
        for repeat in range(3):
            path = OUTPUT / 'inputs' / f'SOBASE-g{graph}-r{repeat}_positions.json'
            if path.exists():
                continue
            profiles = draw_profiles(1000, Random(72000 + graph * 10 + repeat))
            positions, diagnostics = select_positions(
                network, profiles, 200, 73000 + graph * 10 + repeat,
                steps=20000, restarts=4, rho=6)
            save_json(path, {'profiles': [asdict(p) for p in profiles],
                            'positions': {k: sorted(v) for k, v in positions.items()},
                            'diagnostics': diagnostics})
    protocol = {
        **original, 'conditions': {n: settings_for(n) for n in CONDITIONS},
        'families': {n: c['family'] for n, c in CONDITIONS.items()},
        'family_baselines': FAMILY_BASELINES, 'formal_runs': len(CONDITIONS) * 9,
        'input_correction': {
            's_out': 'Add 0.35 reference to four exploratory levels.',
            'strong_fraction': 'Use archived topology, advocates, baselines and random stream; nested h assignment; .5 exactly matches frozen profiles.',
            'excluded': 'SF runs without -fixed suffix changed topology and are retained only as provenance.',
            'observer_sampling': 'Proportional community/fan-rank subsample from archived 50 for fixed graphs; generated graphs sample 36 with original algorithm; no equal-community quota.'},
        'source_sha256': {p.relative_to(PROJECT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted((PROJECT / 'majority').rglob('*.py'))},
        'prepared_sha256': {p.relative_to(PROJECT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in sorted((OUTPUT / 'inputs').glob('*.json'))},
        'unit_sha256': {f'{n}-g{g}-r{r}': group_digest(group_for(n, g, r), settings_for(n))
                       for n in CONDITIONS for g in range(3) for r in range(3)},
    }
    path = OUTPUT / 'execution_protocol.json'
    if path.exists():
        recorded = json.loads(path.read_text(encoding='utf-8'))
        sources = recorded.get('source_sha256',{})
        if (set(sources)==set(protocol['source_sha256']) and
                all(matches_frozen_hash(PROJECT/relative,expected,allow_text_eol=True)
                    for relative,expected in sources.items())):
            protocol['source_sha256']=sources
        if recorded != protocol:
            raise ValueError('Execution inputs differ from sealed protocol')
    else:
        save_json(path, protocol)
    print(f'Frozen {len(CONDITIONS)} conditions / {len(CONDITIONS)*9} formal units', flush=True)

def load_generated_group(name, graph, repeat):
    network=load_network(OUTPUT/'inputs'/f'{name}-network-{graph}.json')
    prepared=json.loads((OUTPUT/'inputs'/f'{name}-g{graph}-r{repeat}_positions.json').read_text())
    seed = (74000 + graph * 10 + repeat if name == 'SOBASE'
            else 64000 + LEGACY_INDEX[name] * 100 + graph * 10 + repeat)
    return {'network':network,'profiles':tuple(Profile(**row) for row in prepared['profiles']),'advocates':frozenset(prepared['positions']['TH']),'seed':seed}


def group_for(name, graph, repeat):
    if CONDITIONS[name]['family'] in NETWORK_FAMILIES:
        return load_generated_group(name, graph, repeat)
    group = load_frozen_group(graph, repeat, observer_count=OBSERVER_COUNT,
                              observer_seed=65000 + graph * 10 + repeat)
    group['seed'] = group['group_seed']
    if CONDITIONS[name]['family'] == 'strong_fraction':
        group['profiles'] = strength_profiles(group['profiles'], CONDITIONS[name]['strong_fraction'],
                                               75000 + graph * 10 + repeat)
    return group


def group_digest(group, settings):
    return digest({'network': group['network'], 'profiles': group['profiles'],
                   'advocates': group['advocates'], 'settings': settings, 'seed': group['seed']})


def unit_path(name, graph, repeat, attempt=0):
    suffix = '-fixed' if CONDITIONS[name]['family'] == 'strong_fraction' else ''
    retry = f'-retry{attempt}' if attempt else ''
    return OUTPUT / 'runs' / f'{name}-g{graph}-r{repeat}{suffix}{retry}'


def validate_result(path, name, graph, repeat, expected_digest):
    result = json.loads((path / 'result.json').read_text(encoding='utf-8'))
    if (result['settings'] != settings_for(name) or len(result['metrics']) != 15
            or [m['round'] for m in result['metrics']] != list(range(1, 16))
            or result['size'] != 1000 or result['k'] != 200):
        raise ValueError(f'Unexpected settings or incomplete result: {path}')
    with gzip.open(path / 'trajectory.jsonl.gz', 'rt', encoding='utf-8') as source:
        entry = json.loads(next(source))
    m = entry['data']
    if entry['kind'] != 'manifest' or len(m['network']['observers']) != OBSERVER_COUNT:
        raise ValueError(f'Unexpected manifest: {path}')
    actual = digest({'network': m['network'], 'profiles': m['profiles'],
                     'advocates': m['advocates'], 'settings': m['settings'], 'seed': m['group_seed']})
    if actual != expected_digest:
        raise ValueError(f'Frozen unit identity differs: {path}')
    return {'condition': name, 'graph': graph, 'repeat': repeat,
            'run_path': path.relative_to(PROJECT).as_posix(), **result}


def collect_results():
    """Accept only complete runs with the sealed condition and input identity."""
    protocol = json.loads((OUTPUT / 'execution_protocol.json').read_text(encoding='utf-8'))
    rows, missing = [], []
    for name in CONDITIONS:
        for graph in range(3):
            for repeat in range(3):
                first = unit_path(name, graph, repeat)
                paths = [first, *sorted(first.parent.glob(first.name + '-retry*'),
                                       key=lambda p: int(p.name.rsplit('retry', 1)[1]))]
                complete = [p for p in paths if (p / 'result.json').exists()]
                if len(complete) > 1:
                    raise ValueError(f'Duplicate completed unit: {first.name}')
                if not complete:
                    missing.append({'condition': name, 'graph': graph, 'repeat': repeat})
                    continue
                expected = protocol['unit_sha256'][f'{name}-g{graph}-r{repeat}']
                rows.append(validate_result(complete[0], name, graph, repeat, expected))
    return rows, missing


def status():
    rows, missing = collect_results()
    by_condition = {name: sum(r['condition'] == name for r in rows) for name in CONDITIONS}
    data = {'complete': len(rows), 'required': len(CONDITIONS) * 9,
            'by_condition': by_condition, 'missing': missing}
    write_json(OUTPUT / 'completion.json', data)
    print(json.dumps({k: v for k, v in data.items() if k != 'missing'}, ensure_ascii=False))
    return rows, missing


def audit():
    """Independently recompute metrics from raw trajectories; no model calls."""
    from scripts.audit_extensions import replay_trajectory
    rows, missing = collect_results()
    def replay(row):
        path = PROJECT / row['run_path']
        result = replay_trajectory(path.parent.parent, path.name,
                                   observer_count=36, rounds_count=15, tail_rounds=5)
        return {'condition': row['condition'], 'graph': row['graph'], 'repeat': row['repeat'],
                'run_path': row['run_path'],
                'result_sha256': hashlib.sha256((path / 'result.json').read_bytes()).hexdigest(),
                'trajectory_sha256': hashlib.sha256((path / 'trajectory.jsonl.gz').read_bytes()).hexdigest(),
                **result}
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(replay, rows))
    write_json(OUTPUT / 'audit.json', {
        'verified_runs': len(records), 'required_runs': len(CONDITIONS) * 9,
        'replay_source_sha256': hashlib.sha256((PROJECT/'scripts/audit_extensions.py').read_bytes()).hexdigest(),
        'missing': missing, 'records': records,
        'scope': 'Independent raw trajectory replay of every completed formal unit; incomplete batch is never labelled complete.'})
    print(f'Independently verified {len(records)}/{len(CONDITIONS)*9} formal trajectories')


def analyze():
    """Run the same complete-unit inference for each four-level variable."""
    from scripts.ext_common import convergence_summary, persistence_rows_v2, csv_file
    rows, missing = collect_results()
    if missing:
        raise ValueError(f'{len(missing)} formal units still missing; refusing final analysis')
    audit_record = json.loads((OUTPUT / 'audit.json').read_text(encoding='utf-8'))
    if audit_record['missing'] or audit_record['verified_runs'] != len(rows):
        raise ValueError('Full independent audit must pass before final analysis')
    inference, summary = {}, []
    for family, baseline in FAMILY_BASELINES.items():
        members = [r for r in rows if CONDITIONS[r['condition']]['family'] == family]
        names = [n for n, c in CONDITIONS.items() if c['family'] == family]
        comparisons = [(n, baseline) for n in names if n != baseline]
        inference_fn = unpaired_condition_inference if family in NETWORK_FAMILIES else paired_condition_inference
        outcomes = {field: inference_fn(tail_rows_v2(members, field), comparisons)
                    for field in METRICS}
        inference[family] = {
            'baseline': baseline, 'conditions': names, 'outcomes': outcomes,
            'persistence': inference_fn(persistence_rows_v2(members), comparisons),
            'convergence': convergence_summary(members),
            'scope': 'conditional on three fixed graphs' if family in NETWORK_FAMILIES
                     else 'paired frozen graphs/profiles/advocates/random streams'}
        for name in names:
            rr = [r for r in members if r['condition'] == name]
            summary.append({'family': family, 'condition': name, 'observers': 36, 'runs':len(rr),
                            **{f: float(np.mean([r['summary'][f] for r in rr])) for f in METRICS}})
    csv_file(OUTPUT / 'summary.csv', summary)
    write_json(OUTPUT / 'results.json', rows)
    write_json(OUTPUT / 'inference.json', inference)
    print('Final inference complete for all ten new-variable families')


def require_gateway():
    """Check credit once before starting a pool, without exposing credentials."""
    config, key = load_settings(PROJECT / '.env')
    client = open_client(config, key)
    try:
        response = client.chat.completions.create(
            model=config.model,
            messages=[{'role': 'user', 'content': 'Return {"ready":true} only.'}],
            max_tokens=30, temperature=0,
            extra_body={'thinking': {'type': 'disabled'}})
        if not response.choices or response.choices[0].finish_reason != 'stop':
            raise RuntimeError('Gateway readiness response was incomplete')
    except Exception as exc:
        status_code = getattr(exc, 'status_code', None)
        if status_code == 402:
            raise RuntimeError('Gateway HTTP 402: insufficient balance; no experiment jobs started.') from None
        if status_code is not None:
            raise RuntimeError(f'Gateway HTTP {status_code}; no experiment jobs started.') from None
        raise RuntimeError(f'Gateway readiness failed ({type(exc).__name__}); no experiment jobs started.') from None
    finally:
        client.close()

def run(workers=4, names=None):
    protocol=json.loads((OUTPUT/'execution_protocol.json').read_text(encoding='utf-8'))
    verify_frozen_inputs(protocol)
    for relative, expected in {**protocol['prepared_sha256'], **protocol['source_sha256']}.items():
        if not matches_frozen_hash(PROJECT/relative,expected,
                                   allow_text_eol=relative in protocol['source_sha256']):
            raise ValueError(f'Sealed input changed: {relative}')
    _,bank=load_bank(active_bank())
    selected = list(CONDITIONS) if names is None else names
    if set(selected) - CONDITIONS.keys():
        raise ValueError('Unknown condition selection')
    # Independent trailing conditions may run in another process. Keep status
    # files separate; accepted results still come from the frozen unit catalog.
    suffix = '' if names is None else '.' + '-'.join(selected)
    jobs=[(name,g,r) for name in selected for g in range(3) for r in range(3)]
    _, missing = collect_results()
    if any(row['condition'] in selected for row in missing):
        require_gateway()
    def execute(job):
        name,g,r=job; retry=0
        unit = f'{name}-g{g}-r{r}'
        expected = protocol['unit_sha256'][unit]
        while True:
            output = unit_path(name, g, r, retry)
            if (output/'result.json').exists(): return validate_result(output, name, g, r, expected)
            if not (output/'calls.jsonl').exists(): break
            retry+=1
        group=group_for(name,g,r)
        if group_digest(group, settings_for(name)) != expected:
            raise ValueError(f'Input mismatch before model call: {unit}')
        try:
            result=run_one(group['network'],group['profiles'],group['advocates'],bank,settings_for(name),group['seed'],'TH',output,True)
            return validate_result(output, name, g, r, expected)
        except Exception as exc:
            # Preserve the failed unit and let the remaining pool jobs finish;
            # a later resume will allocate a retry run ID for this unit.
            return {'condition':name,'graph':g,'repeat':r,'error':repr(exc)}
    results=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(execute, job): job for job in jobs}
        for future in as_completed(futures):
            row = future.result()
            results.append(row)
            write_json(OUTPUT/f'run_progress{suffix}.json', {
                'returned':len(results),'requested':len(jobs),
                'complete':sum('error' not in r for r in results),
                'errors':[r for r in results if 'error' in r]})
    results.sort(key=lambda r: (list(CONDITIONS).index(r['condition']), r['graph'],r['repeat']))
    write_json(OUTPUT/f'last_attempt{suffix}.json',results)
    accepted, missing = status()
    if not missing:
        write_json(OUTPUT/'results.json',accepted)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('prepare','run','status','audit','analyze'))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--conditions', nargs='+')
    args=parser.parse_args()
    if args.stage == 'prepare':
        prepare()
    elif args.stage == 'run':
        run(args.workers, args.conditions)
    else:
        {'status':status, 'audit':audit, 'analyze':analyze}[args.stage]()

if __name__=='__main__': main()
