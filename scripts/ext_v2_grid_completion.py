"""Complete the missing four-level conditions for existing v2 variables (50 observers)."""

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
    FROZEN_SETTINGS,
    V2_SETTINGS,
    frozen_input_hashes,
    load_frozen_group,
    paired_condition_inference,
    runner_sha256,
    tail_rows_v2,
    unpaired_condition_inference,
    verify_frozen_inputs,
    write_archive_manifest,
    write_json,
)
from scripts.majority_study import (
    active_bank,
    draw_profiles,
    load_bank,
    make_network,
    network_config,
    run_one,
    save_json,
    select_positions,
)

PROJECT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT / "experiments/2026-11-22-gxy-v2-grid-completion"
BASE = {**V2_SETTINGS, "alpha": 0.05, "beta": 10, "llm_workers": 2}
CONDITIONS = {
    "EX_THETA_NEG3": {"family": "expression", "label": "theta_d=-3", "theta_d": -3.0},
    "EX_KAPPA_0": {"family": "expression", "label": "kappa=0", "kappa": 0.0},
    "EX_KAPPA_15": {"family": "expression", "label": "kappa=1.5", "kappa": 1.5},
    "FB_BETA5": {"family": "feedback", "label": "beta=5", "beta": 5.0},
    "FB_ALPHA001": {"family": "feedback", "label": "alpha=0.01", "alpha": 0.01},
    "NW_SIN2": {"family": "network", "label": "s_in=2", "s_in": 2.0},
    "NW_W8": {"family": "network", "label": "w=0.8", "w": 0.8},
}
NETWORK_NAMES = {name for name, value in CONDITIONS.items() if value["family"] == "network"}
INDEX = {name: index + 5 for index, name in enumerate(sorted(NETWORK_NAMES))}
METRICS = ("perceived_majority", "feed_majority", "public_conformity", "opponent_silence")


def settings_for(name: str) -> dict:
    value = CONDITIONS[name]
    settings = {**BASE}
    if "theta_d" in value:
        theta = list(settings["theta"]); theta[2] = value["theta_d"]; settings["theta"] = theta
    for key in ("kappa", "beta", "alpha", "s_in", "w"):
        if key in value:
            settings[key] = value[key]
    return settings


def prepare() -> None:
    protocol = {
        "experiment": "gxy-v2-grid-completion-existing-variables",
        "date": "2026-11-22",
        "observer_count": 50,
        "fixed_mainline": {"k": 200, "rho": 6, "position": "TH"},
        "conditions": {name: settings_for(name) for name in CONDITIONS},
        "labels": {name: value["label"] for name, value in CONDITIONS.items()},
        "families": {name: value["family"] for name, value in CONDITIONS.items()},
        "rounds": 15, "tail_rounds": 5,
        "new_runs": len(CONDITIONS) * 9,
        "statistics": "existing v2 variables; 50 observers; expression/feedback paired to archived baselines; network conditions unpaired",
        "frozen_input_sha256": frozen_input_hashes(),
        "runner_sha256": runner_sha256(),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "protocol.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != protocol:
        raise ValueError("grid completion protocol differs")
    if not path.exists():
        write_json(path, protocol)

    for name in NETWORK_NAMES:
        settings = settings_for(name)
        for graph in range(3):
            network_path = OUTPUT / "inputs" / f"{name}-network-{graph}.json"
            if network_path.exists():
                continue
            seed = 51000 + INDEX[name] * 10 + graph
            network = make_network(1000, settings, seed)
            save_artifact(network_path, "network", {
                "seed": seed, "config": network_config(1000, settings),
                "network": network, "statistics": network_statistics(network),
            })
    jobs = [(name, graph, repeat) for name in NETWORK_NAMES
            for graph in range(3) for repeat in range(3)]

    def prepare_group(job):
        name, graph, repeat = job
        path = OUTPUT / "inputs" / f"{name}-g{graph}-r{repeat}_positions.json"
        if path.exists():
            return
        network = load_network(OUTPUT / "inputs" / f"{name}-network-{graph}.json")
        settings = settings_for(name)
        profiles = draw_profiles(1000, Random(52000 + INDEX[name] * 100 + graph * 10 + repeat))
        positions, diagnostics = select_positions(
            network, profiles, 200, 53000 + INDEX[name] * 100 + graph * 10 + repeat,
            steps=20000, restarts=4, rho=settings["rho"])
        try:
            save_json(path, {"profiles": [p.__dict__ for p in profiles],
                             "positions": {key: sorted(value) for key, value in positions.items()},
                             "diagnostics": diagnostics})
        except FileExistsError:
            # A previously interrupted parallel preparation may have completed
            # this unit between the existence check and the exclusive write.
            pass

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(prepare_group, jobs))


def _network_group(name: str, graph: int, repeat: int) -> dict:
    network = load_network(OUTPUT / "inputs" / f"{name}-network-{graph}.json")
    prepared = json.loads((OUTPUT / "inputs" / f"{name}-g{graph}-r{repeat}_positions.json").read_text())
    return {"network": network, "profiles": tuple(Profile(**row) for row in prepared["profiles"]),
            "advocates": frozenset(prepared["positions"]["TH"]),
            "seed": 54000 + INDEX[name] * 100 + graph * 10 + repeat}


def run() -> None:
    protocol = json.loads((OUTPUT / "protocol.json").read_text(encoding="utf-8"))
    verify_frozen_inputs(protocol)
    _, bank = load_bank(active_bank())
    jobs = [(name, graph, repeat) for name in CONDITIONS
            for graph in range(3) for repeat in range(3)]

    def execute(job):
        name, graph, repeat = job
        output = OUTPUT / "runs" / f"{name}-g{graph}-r{repeat}"
        retry = 0
        while True:
            if (output / "result.json").exists():
                return {"condition": name, "graph": graph, "repeat": repeat,
                        **json.loads((output / "result.json").read_text(encoding="utf-8"))}
            if not (output / "calls.jsonl").exists():
                break
            retry += 1
            output = OUTPUT / "runs" / f"{name}-g{graph}-r{repeat}-retry{retry}"
        if name in NETWORK_NAMES:
            group = _network_group(name, graph, repeat)
        else:
            group = load_frozen_group(graph, repeat)
            group["seed"] = group["group_seed"]
        result = run_one(group["network"], group["profiles"], group["advocates"], bank,
                         settings_for(name), group["seed"], "TH", output, True)
        return {"condition": name, "graph": graph, "repeat": repeat, **result}

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(execute, jobs))
    write_json(OUTPUT / "results.json", results)


def _rows(results):
    return [{"condition": row["condition"], "graph": row["graph"], "repeat": row["repeat"],
             "summary": {**row["summary"], "perceived_majority": float(np.mean(
                 [m["perceived_majority"] for m in row["metrics"][-5:]]))},
             "metrics": row["metrics"]} for row in results]


def analyze() -> None:
    results = json.loads((OUTPUT / "results.json").read_text(encoding="utf-8"))
    if len(results) != 63 or any(len(row["metrics"]) != 15 for row in results):
        raise ValueError("grid completion is incomplete")
    rows = _rows(results)
    sources = {
        "expression": json.loads((PROJECT / "experiments/2026-11-21-ext-expression/results.json").read_text()),
        "feedback": json.loads((PROJECT / "experiments/2026-11-21-ext-feedback/results.json").read_text()),
        "network": json.loads((PROJECT / "experiments/2026-11-21-ext-network/results.json").read_text()),
    }
    outputs = {}
    for family, baseline_name in (("expression", "E0"), ("feedback", "FB0"), ("network", "NW0")):
        base = _rows([{**row, "condition": baseline_name} for row in sources[family]
                      if row["condition"] == baseline_name])
        family_rows = [row for row in rows if CONDITIONS[row["condition"]]["family"] == family]
        combined = base + family_rows
        comparisons = [[row["condition"], baseline_name] for row in family_rows[:0]]
        names = sorted({row["condition"] for row in family_rows})
        comparisons = [[name, baseline_name] for name in names]
        if family == "network":
            inf = {}
            for field in METRICS:
                field_rows = [{**row, "summary": {**row["summary"],
                             "perceived_majority": float(np.mean(
                                 [m[field] for m in row["metrics"][-5:]]))}}
                               for row in combined]
                inf[field] = unpaired_condition_inference(field_rows, comparisons)
        else:
            inf = {field: paired_condition_inference(tail_rows_v2(combined, field), comparisons)
                   for field in METRICS}
        outputs[family] = inf
    write_json(OUTPUT / "inference.json", outputs)
    write_archive_manifest(OUTPUT)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("stage", choices=("prepare", "run", "analyze"))
    args = parser.parse_args(); {"prepare": prepare, "run": run, "analyze": analyze}[args.stage]()


if __name__ == "__main__":
    main()
