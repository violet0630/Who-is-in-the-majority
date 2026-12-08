"""Low-cost v2 mechanism screening for gxy-owned extension parameters."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from scripts.ext_common import (
    V2_SETTINGS,
    csv_file,
    frozen_input_hashes,
    load_frozen_group,
    paired_condition_inference,
    persistence_rows_v2,
    runner_sha256,
    tail_rows_v2,
    verify_frozen_inputs,
    write_archive_manifest,
    write_json,
)
from scripts.majority_study import active_bank, load_bank, run_one

PROJECT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT / "experiments/2026-11-22-gxy-v2-mechanism-grid" / "gamma-screen"
CONFIRM_OUTPUT = PROJECT / "experiments/2026-11-22-gxy-v2-mechanism-grid" / "gamma-confirm"
BASELINE_RESULTS = PROJECT / "experiments/2026-11-21-ext-expression" / "results.json"
OBSERVER_COUNT = 20
OBSERVER_SEED_BASE = 20261122
CONDITIONS = {
    "G0": {"label": "gamma=0", "gamma": 0.0},
    "G05": {"label": "gamma=0.5", "gamma": 0.5},
    "G1": {"label": "gamma=1 基准", "gamma": 1.0},
    "G2": {"label": "gamma=2", "gamma": 2.0},
}
COMPARISONS = [[condition, "G1"] for condition in ("G0", "G05", "G2")]
METRICS = ("perceived_majority", "feed_majority", "public_conformity", "opponent_silence")
BASE_SETTINGS = {**V2_SETTINGS, "alpha": 0.05, "beta": 10, "llm_workers": 2}


def settings_for(condition: str) -> dict:
    settings = {**BASE_SETTINGS}
    settings["gamma"] = CONDITIONS[condition]["gamma"]
    return settings


def prepare() -> None:
    protocol = {
        "experiment": "gxy-v2-mechanism-grid-gamma-screen",
        "date": "2026-11-22",
        "stage": "screening",
        "observer_count": OBSERVER_COUNT,
        "observer_selection": "deterministic proportional allocation across frozen community/fan-rank strata",
        "observer_seed_base": OBSERVER_SEED_BASE,
        "fixed_mainline": {"k": 200, "rho": 6, "position": "TH"},
        "rounds": 15,
        "tail_rounds": 5,
        "conditions": {name: settings_for(name) for name in CONDITIONS},
        "labels": {name: value["label"] for name, value in CONDITIONS.items()},
        "comparisons": COMPARISONS,
        "primary_outcomes": list(METRICS),
        "statistics": "paired groups; 20-observer screening only; graph-stratified bootstrap; exact sign-flip; Holm over gamma comparisons",
        "confirmatory_rule": "Only conditions with stable direction, a turn, or a coherent mediator pattern are rerun with 50 observers.",
        "new_runs": len(CONDITIONS) * 3 * 3,
        "frozen_input_sha256": frozen_input_hashes(),
        "runner_sha256": runner_sha256(),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "protocol.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Gamma screening protocol differs from the frozen protocol")
    if not path.exists():
        write_json(path, protocol)


def run() -> None:
    protocol = json.loads((OUTPUT / "protocol.json").read_text(encoding="utf-8"))
    verify_frozen_inputs(protocol)
    _, bank = load_bank(active_bank())
    jobs = [(condition, graph, repeat) for condition in CONDITIONS
            for graph in range(3) for repeat in range(3)]

    def execute(job):
        condition, graph, repeat = job
        group = load_frozen_group(
            graph, repeat, observer_count=OBSERVER_COUNT,
            observer_seed=OBSERVER_SEED_BASE + graph * 10 + repeat,
        )
        output = OUTPUT / "runs" / f"{condition}-g{graph}-r{repeat}"
        if (output / "result.json").exists():
            return {"condition": condition, "graph": graph, "repeat": repeat,
                    **json.loads((output / "result.json").read_text(encoding="utf-8"))}
        result = run_one(group["network"], group["profiles"], group["advocates"], bank,
                         settings_for(condition), group["group_seed"], "TH", output, True)
        return {"condition": condition, "graph": graph, "repeat": repeat, **result}

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(execute, jobs))
    write_json(OUTPUT / "results.json", results)


def _rows(results: list[dict]) -> list[dict]:
    return [{
        "condition": row["condition"],
        "graph": row["graph"],
        "repeat": row["repeat"],
        "summary": {**row["summary"], "perceived_majority": float(np.mean(
            [metric["perceived_majority"] for metric in row["metrics"][-5:]]))},
        "metrics": row["metrics"],
    } for row in results]


def analyze() -> None:
    results = json.loads((OUTPUT / "results.json").read_text(encoding="utf-8"))
    expected = {(condition, graph, repeat) for condition in CONDITIONS
                for graph in range(3) for repeat in range(3)}
    actual = {(row["condition"], row["graph"], row["repeat"]) for row in results}
    if actual != expected or any(len(row["metrics"]) != 15 for row in results):
        raise ValueError("Gamma screening grid is incomplete")
    rows = _rows(results)
    inference = {field: paired_condition_inference(tail_rows_v2(rows, field), COMPARISONS)
                 for field in METRICS}
    persistence = paired_condition_inference(persistence_rows_v2(rows), COMPARISONS)
    summary = [{
        "condition": condition,
        "label": CONDITIONS[condition]["label"],
        **{field: float(np.mean([row["summary"][field] for row in rows
                                  if row["condition"] == condition])) for field in METRICS},
    } for condition in CONDITIONS]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    csv_file(OUTPUT / "summary.csv", summary)
    write_json(OUTPUT / "inference.json", {
        "observer_count": OBSERVER_COUNT,
        "outcomes": inference,
        "persistence": persistence,
        "scope": "v2 rules, fixed network/profiles/TH positions, reduced observer screening cohort",
    })
    lines = [
        "# gxy v2 机制筛选：gamma",
        "",
        f"筛选阶段使用 {OBSERVER_COUNT} 名观测者；k=200、rho=6、TH、15轮。结果只用于决定50名观测者确认条件。",
        "",
        "| 条件 | Qill | J | C | S− |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append("| {label} | {perceived_majority:.2%} | {feed_majority:.2%} | "
                     "{public_conformity:.2%} | {opponent_silence:.2%} |".format(**row))
    lines.extend(["", "筛选统计和持续性推断见 `inference.json`；未通过确认阶段前，不将本批作为正式总体结论。"])
    (OUTPUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_archive_manifest(OUTPUT)


def prepare_confirm() -> None:
    baseline_protocol = PROJECT / "experiments/2026-11-21-ext-expression" / "protocol.json"
    if not BASELINE_RESULTS.exists() or not baseline_protocol.exists():
        raise FileNotFoundError("v2 expression baseline is required for gamma confirmation")
    protocol = {
        "experiment": "gxy-v2-mechanism-grid-gamma-confirm",
        "date": "2026-11-22",
        "stage": "confirmatory",
        "observer_count": 50,
        "fixed_mainline": {"k": 200, "rho": 6, "position": "TH"},
        "condition": {"label": "gamma=2", "gamma": 2.0},
        "baseline_source": "experiments/2026-11-21-ext-expression/results.json (E0, gamma=1)",
        "baseline_sha256": hashlib.sha256(BASELINE_RESULTS.read_bytes()).hexdigest(),
        "rounds": 15,
        "tail_rounds": 5,
        "primary_outcomes": list(METRICS),
        "statistics": "paired groups; 50-observer confirmation; graph-stratified bootstrap; exact sign-flip",
        "new_runs": 9,
        "frozen_input_sha256": frozen_input_hashes(),
        "runner_sha256": runner_sha256(),
    }
    CONFIRM_OUTPUT.mkdir(parents=True, exist_ok=True)
    path = CONFIRM_OUTPUT / "protocol.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Gamma confirmation protocol differs from the frozen protocol")
    if not path.exists():
        write_json(path, protocol)


def run_confirm() -> None:
    protocol = json.loads((CONFIRM_OUTPUT / "protocol.json").read_text(encoding="utf-8"))
    verify_frozen_inputs(protocol)
    current_baseline_hash = hashlib.sha256(BASELINE_RESULTS.read_bytes()).hexdigest()
    if current_baseline_hash != protocol["baseline_sha256"]:
        raise ValueError("v2 expression baseline changed after confirmation freeze")
    _, bank = load_bank(active_bank())
    jobs = [(graph, repeat) for graph in range(3) for repeat in range(3)]

    def execute(job):
        graph, repeat = job
        group = load_frozen_group(graph, repeat)
        output = CONFIRM_OUTPUT / "runs" / f"G2-g{graph}-r{repeat}"
        retry = 0
        while True:
            if (output / "result.json").exists():
                return {"condition": "G2", "graph": graph, "repeat": repeat,
                        **json.loads((output / "result.json").read_text(encoding="utf-8"))}
            if not (output / "calls.jsonl").exists():
                break
            retry += 1
            output = CONFIRM_OUTPUT / "runs" / f"G2-g{graph}-r{repeat}-retry{retry}"
        settings = settings_for("G2")
        result = run_one(group["network"], group["profiles"], group["advocates"], bank,
                         settings, group["group_seed"], "TH", output, True)
        return {"condition": "G2", "graph": graph, "repeat": repeat, **result}

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(execute, jobs))
    write_json(CONFIRM_OUTPUT / "results.json", results)


def analyze_confirm() -> None:
    protocol = json.loads((CONFIRM_OUTPUT / "protocol.json").read_text(encoding="utf-8"))
    baseline = json.loads(BASELINE_RESULTS.read_text(encoding="utf-8"))
    confirm = json.loads((CONFIRM_OUTPUT / "results.json").read_text(encoding="utf-8"))
    baseline = [{**row, "condition": "G1"} for row in baseline
                if row["condition"] == "E0"]
    confirm = [{**row, "condition": "G2"} for row in confirm]
    if len(baseline) != 9 or len(confirm) != 9:
        raise ValueError("Gamma confirmation requires nine baseline and nine treatment runs")
    rows = _rows(baseline + confirm)
    comparisons = [["G2", "G1"]]
    inference = {field: paired_condition_inference(tail_rows_v2(rows, field), comparisons)
                 for field in METRICS}
    persistence = paired_condition_inference(persistence_rows_v2(rows), comparisons)
    summary = [{
        "condition": condition,
        "label": "gamma=2" if condition == "G2" else "gamma=1 基准",
        **{field: float(np.mean([row["summary"][field] for row in rows
                                  if row["condition"] == condition])) for field in METRICS},
    } for condition in ("G1", "G2")]
    csv_file(CONFIRM_OUTPUT / "summary.csv", summary)
    write_json(CONFIRM_OUTPUT / "inference.json", {
        "observer_count": protocol["observer_count"],
        "baseline_source": protocol["baseline_source"],
        "outcomes": inference,
        "persistence": persistence,
        "scope": "v2 rules, fixed network/profiles/TH positions, 50-observer confirmation",
    })
    lines = [
        "# gxy v2 机制确认：gamma=2",
        "",
        "确认阶段使用 50 名观测者；基准复用 v2 表达实验 E0（gamma=1）的 9 条完整轨迹。",
        "",
        "| 条件 | Qill | J | C | S− |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append("| {label} | {perceived_majority:.2%} | {feed_majority:.2%} | "
                     "{public_conformity:.2%} | {opponent_silence:.2%} |".format(**row))
    lines.extend(["", "正式结论以 inference.json 的配对区间和 Holm 口径为准。"])
    (CONFIRM_OUTPUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_archive_manifest(CONFIRM_OUTPUT)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "run", "analyze",
                                           "prepare-confirm", "run-confirm", "analyze-confirm"))
    args = parser.parse_args()
    {
        "prepare": prepare, "run": run, "analyze": analyze,
        "prepare-confirm": prepare_confirm, "run-confirm": run_confirm,
        "analyze-confirm": analyze_confirm,
    }[args.stage]()


if __name__ == "__main__":
    main()
