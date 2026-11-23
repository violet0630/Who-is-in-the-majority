"""Run all new v2 extension variables with a fixed 36-observer cohort."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random

import numpy as np

from majority.artifacts import load_network, save_artifact
from majority.models import Profile
from majority.network import network_statistics
from scripts.ext_common import (
    V2_SETTINGS, frozen_input_hashes, load_frozen_group, runner_sha256,
    paired_condition_inference, tail_rows_v2, unpaired_condition_inference,
    verify_frozen_inputs, write_archive_manifest, write_json,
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

def settings_for(name):
    settings = {**BASE}
    settings.update({k:v for k,v in CONDITIONS[name].items() if k not in ("family",)})
    return settings

def draw_profiles_fraction(size, seed, fraction):
    rng = Random(seed)
    baselines = [rng.betavariate(.24, .85) for _ in range(size)]
    strong_count = round(size * fraction)
    strong = set(rng.sample(range(size), strong_count))
    return tuple(Profile(baseline, .8 if i in strong else .4) for i, baseline in enumerate(baselines))

def prepare():
    protocol = {
        "experiment": "gxy-v2-new-extension-variables",
        "date": "2026-11-23", "observer_count": OBSERVER_COUNT,
        "fixed_mainline": {"k": 200, "rho": 6, "position": "TH"},
        "rounds": 15, "tail_rounds": 5,
        "conditions": {name: settings_for(name) for name in CONDITIONS},
        "families": {name: value["family"] for name,value in CONDITIONS.items()},
        "new_runs": len(CONDITIONS)*9,
        "statistics": "each family has a 36-observer baseline; paired for fixed inputs, unpaired for regenerated networks",
        "frozen_input_sha256": frozen_input_hashes(), "runner_sha256": runner_sha256(),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path=OUTPUT/'protocol.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != protocol:
        raise ValueError('new-variable protocol differs')
    if not path.exists(): write_json(path, protocol)
    # Generate network/profile inputs for network and profile families.
    for name, value in CONDITIONS.items():
        if value["family"] not in NETWORK_FAMILIES and value["family"] not in PROFILE_FAMILIES:
            continue
        settings=settings_for(name)
        for graph in range(3):
            network_path=OUTPUT/'inputs'/f'{name}-network-{graph}.json'
            if network_path.exists(): continue
            seed=61000+sorted(CONDITIONS).index(name)*10+graph
            network=make_network(1000, settings, seed)
            save_artifact(network_path,'network',{'seed':seed,'config':network_config(1000,settings),'network':network,'statistics':network_statistics(network)})
        for graph in range(3):
            for repeat in range(3):
                pos_path=OUTPUT/'inputs'/f'{name}-g{graph}-r{repeat}_positions.json'
                if pos_path.exists(): continue
                network=load_network(OUTPUT/'inputs'/f'{name}-network-{graph}.json')
                if value['family']=='strong_fraction':
                    profiles=draw_profiles_fraction(1000,62000+sorted(CONDITIONS).index(name)*100+graph*10+repeat,value['strong_fraction'])
                else:
                    profiles=draw_profiles(1000,Random(62000+sorted(CONDITIONS).index(name)*100+graph*10+repeat))
                positions,diagnostics=select_positions(network,profiles,200,63000+sorted(CONDITIONS).index(name)*100+graph*10+repeat,steps=20000,restarts=4,rho=settings['rho'])
                save_json(pos_path,{'profiles':[p.__dict__ for p in profiles],'positions':{k:sorted(v) for k,v in positions.items()},'diagnostics':diagnostics})

def load_generated_group(name, graph, repeat):
    network=load_network(OUTPUT/'inputs'/f'{name}-network-{graph}.json')
    prepared=json.loads((OUTPUT/'inputs'/f'{name}-g{graph}-r{repeat}_positions.json').read_text())
    return {'network':network,'profiles':tuple(Profile(**row) for row in prepared['profiles']),'advocates':frozenset(prepared['positions']['TH']),'seed':64000+sorted(CONDITIONS).index(name)*100+graph*10+repeat}

def run():
    protocol=json.loads((OUTPUT/'protocol.json').read_text())
    verify_frozen_inputs(protocol); _,bank=load_bank(active_bank())
    jobs=[(name,g,r) for name in CONDITIONS for g in range(3) for r in range(3)]
    def execute(job):
        name,g,r=job; output=OUTPUT/'runs'/f'{name}-g{g}-r{r}'; retry=0
        while True:
            if (output/'result.json').exists(): return {'condition':name,'graph':g,'repeat':r,**json.loads((output/'result.json').read_text())}
            if not (output/'calls.jsonl').exists(): break
            retry+=1; output=OUTPUT/'runs'/f'{name}-g{g}-r{r}-retry{retry}'
        family=CONDITIONS[name]['family']
        if family in NETWORK_FAMILIES or family in PROFILE_FAMILIES: group=load_generated_group(name,g,r)
        else:
            group=load_frozen_group(g,r,observer_count=OBSERVER_COUNT,observer_seed=65000+g*10+r); group['seed']=group['group_seed']
        try:
            result=run_one(group['network'],group['profiles'],group['advocates'],bank,settings_for(name),group['seed'],'TH',output,True)
            return {'condition':name,'graph':g,'repeat':r,**result}
        except Exception as exc:
            # Preserve the failed unit and let the remaining pool jobs finish;
            # a later resume will allocate a retry run ID for this unit.
            return {'condition':name,'graph':g,'repeat':r,'error':repr(exc)}
    with ThreadPoolExecutor(max_workers=4) as pool: results=list(pool.map(execute,jobs))
    write_json(OUTPUT/'results.json',results)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('stage',choices=('prepare','run')); args=parser.parse_args(); {'prepare':prepare,'run':run}[args.stage]()

if __name__=='__main__': main()
