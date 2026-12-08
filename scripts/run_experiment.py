"""单一配置驱动的实验运行器。

用法:
    python -m scripts.run_experiment run     <preset.json> [--output DIR] [--llm] [--limit G0-r0]
    python -m scripts.run_experiment analyze <preset.json> <results-dir>

所有实验(主实验一/二、三项拓展、v2 十六变量网格)都通过修改一份
configs/experiments/*.json 预设来复现或拓展:预设定义基础设定、
条件表(每条件的参数覆盖)、网络/种子的生成策略与统计口径。
运行结果按 <results-dir>/<条件>-g<图>-r<重复>/ 组织,
analyze 输出逐条件汇总与配对/非配对推断(图内分层 bootstrap + 符号翻转 + Holm)。

无 .env / 无 API 时,观察者感知自动退化为本地作者计数(离线可跑);
需要真实 LLM 感知时用 --llm 并配置 .env。
"""

import argparse
import csv
import gzip
import hashlib
from math import exp, log
import json
import sys
from dataclasses import asdict
from itertools import product
from pathlib import Path
from random import Random

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

preset_path: Path | None = None  # 由 main() 在 run 子命令时设置,测试可 patch

from majority.analysis import measure
from majority.artifacts import load_bank, load_network
from majority.llm import (Completion, JsonChat, LLMError, LLMValidationError, canonical_model,
                          load_prompt, load_settings, open_client, prompt_hash)
from majority.llm_perception import perception_payload
from majority.models import (Coefficients, Profile, RunConfig, Stance, message_order)
from majority.network import Network, NetworkConfig, _connected, _observers
from majority.perception import PerceptionResult
from majority.preparation import draw_profiles, seed_diagnostics
from majority.randomness import RandomStreams
from majority.simulation import Simulation
from majority.nonthinking import NonThinkingError, NonThinkingGuard
from majority.storage import write_record


# ---------------------------------------------------------------- helpers

def save_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)


# ---------------------------------------------------------------- LLM 感知层(与历史运行器同一实现)

def study_llm_config(config):
    merged = {**config}
    merged.setdefault("timeout", 180)
    return merged


def study_transport(config):
    return config.get("transport") or "httpx"


def study_runtime(config):
    control = ({"reasoning_effort": config.reasoning_effort}
               if config.reasoning_effort is not None else {"thinking": "disabled"})
    policy = {"nonthinking_guard_version": 1} if config.reasoning_effort == "none" else {}
    return {"llm": asdict(config), "temperature": 0, **control, **policy}


def parse_attitude(data: dict, allowed: set):
    """拓展一感知输出解析：support/reason/evidence_ids/new_stance 四个字段严格校验。"""
    if set(data) != {"support", "reason", "evidence_ids", "new_stance"}:
        raise ValueError("Exactly support, reason, evidence_ids, new_stance are required")
    support, reason, ids, stance = data["support"], data["reason"], data["evidence_ids"], data["new_stance"]
    if type(support) not in (int, float) or not 0 <= support <= 1:
        raise ValueError("support must be a number between 0 and 1")
    if not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 120:
        raise ValueError("reason must contain 1 to 120 characters")
    if not isinstance(ids, list) or len(ids) > 5 or any(not isinstance(x, str) for x in ids):
        raise ValueError("evidence_ids must contain at most five strings")
    if len(set(ids)) != len(ids) or not set(ids) <= allowed:
        raise ValueError(f"Unknown or duplicate evidence IDs: {sorted(set(ids) - allowed)}")
    if type(stance) is not int or stance not in (1, -1):
        raise ValueError("new_stance must be the integer 1 or -1")
    return float(support), reason, tuple(ids), stance

class StudyChat(JsonChat):
    """Record explicit reasoning controls in requests and cache identities."""
    def __init__(self, client, config, audit, reuse_log=None, *, nonthinking_guard=None):
        super().__init__(client, config, audit, reuse_log)
        if nonthinking_guard is not None and config.reasoning_effort != "none":
            raise ValueError("A nonthinking guard requires reasoning_effort=none")
        self.nonthinking_guard = (nonthinking_guard if nonthinking_guard is not None
                                 else NonThinkingGuard() if config.reasoning_effort == "none" else None)
        self.invalid_reuse = {}
        self.cache_source_models = {}
        if reuse_log:
            legacy_ok, legacy_invalid = {}, {}
            with reuse_log.open(encoding="utf-8") as stream:
                for line in stream:
                    item = json.loads(line)["data"]
                    if item["status"] == "invalid_response":
                        key = json.dumps([item["task"], item["payload"], item["context"], item["prompt_sha256"],
                                          canonical_model(item["model"]), item["temperature"], item["max_tokens"]], sort_keys=True)
                        self.invalid_reuse[key] = item["response"]
                    if config.model == "deepseek-v4-flash" and item["model"] == "deepseek-flash":
                        if item["status"] not in ("ok", "invalid_response"):
                            continue
                        key = json.dumps([item["task"], item["payload"], item["context"], item["prompt_sha256"],
                                          canonical_model(config.model), item["temperature"], item["max_tokens"]], sort_keys=True)
                        target = legacy_ok if item["status"] == "ok" else legacy_invalid
                        target[key] = item["response"]
            for key, response in legacy_invalid.items():
                if key not in legacy_ok:
                    self.reuse.pop(key, None)
                    self.invalid_reuse[key] = response
                    self.cache_source_models[key] = "deepseek-flash"
            for key, response in legacy_ok.items():
                self.reuse[key] = response
                self.invalid_reuse.pop(key, None)
                self.cache_source_models[key] = "deepseek-flash"

    def request(self, prompt, payload, parse, *, temperature, context=None):
        for attempt in range(3):
            try:
                return self._request_once(prompt, payload, parse, temperature=temperature, context=context)
            except LLMValidationError:
                raise
            except LLMError:
                if attempt == 2:
                    raise
                sleep(1 + 2 * attempt)

    def _request_once(self, prompt, payload, parse, *, temperature, context=None):
        if self.nonthinking_guard is not None:
            self.nonthinking_guard.check()
        system = load_prompt(prompt)
        transport = study_transport(self.config)
        control = ({"reasoning_effort": self.config.reasoning_effort,
                    "base_url": self.config.base_url}
                   if self.config.reasoning_effort is not None else {"thinking": "disabled"})
        context = {**(context or {}), **control}
        record = {"task": prompt, "context": context, "model": self.config.model,
                  "canonical_model": canonical_model(self.config.model),
                  "prompt_sha256": hashlib.sha256(system.encode()).hexdigest(),
                  "temperature": temperature, "max_tokens": self.config.max_tokens,
                  **transport, "payload": payload}
        cache_key = json.dumps([prompt, payload, context, record["prompt_sha256"],
                                canonical_model(self.config.model), temperature, self.config.max_tokens], sort_keys=True)
        start = perf_counter()
        record["reused"] = cache_key in self.reuse or cache_key in self.invalid_reuse
        if record["reused"]:
            record["cache_source_model"] = self.cache_source_models.get(cache_key, self.config.model)
        try:
            if record["reused"]:
                saved = self.reuse.get(cache_key) or self.invalid_reuse[cache_key]
                response = ChatCompletion.model_validate(saved)
            else:
                with GATEWAY_SLOTS:
                    if self.nonthinking_guard is not None:
                        self.nonthinking_guard.check()
                    response = self.client.chat.completions.create(model=self.config.model,
                        messages=[{"role": "system", "content": system},
                                  {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                        temperature=temperature, max_tokens=self.config.max_tokens,
                        **transport,
                        **({"response_format": {"type": "json_object"}}
                           if self.config.reasoning_effort is None else {}))
        except (APIConnectionError, APIStatusError) as exc:
            record.update(status="api_error", error=type(exc).__name__, elapsed_seconds=perf_counter() - start)
            self._record(record)
            raise LLMError(f"{prompt}: {type(exc).__name__}; see audit log") from None
        elapsed = perf_counter() - start
        record.update(response=response.model_dump(mode="json"), elapsed_seconds=elapsed)
        if self.nonthinking_guard is not None:
            try:
                record["nonthinking_check"] = self.nonthinking_guard.inspect(response, self.config.max_tokens)
            except NonThinkingError as exc:
                record.update(status="rejected_nonthinking", error=str(exc))
                self._record(record)
                raise
        try:
            if not response.choices or response.choices[0].finish_reason != "stop":
                raise ValueError("Incomplete response")
            content = response.choices[0].message.content
            data = json.loads(content)
            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object")
            parsed = parse(data)
        except (ValueError, KeyError, TypeError) as exc:
            record.update(status="invalid_response", error=str(exc))
            self._record(record)
            raise LLMValidationError(str(exc)) from None
        record["status"] = "ok"
        self._record(record)
        usage = response.usage
        return parsed, Completion(content, response.id, response.model,
            usage.prompt_tokens if usage else None, usage.completion_tokens if usage else None, elapsed)


class StudyPerception:
    def __init__(self, chat, topic, scenario, run_id, attitude=False):
        self.chat, self.topic, self.scenario, self.run_id = chat, topic, scenario, run_id
        self.attitude = attitude

    def estimate(self, request):
        payload = perception_payload(self.topic, request, self.scenario)
        allowed = {message["id"] for exposure in (*payload["history"], payload["current"])
                   for message in (*exposure["messages"], *exposure["context"])}
        payload["allowed_evidence_ids"] = sorted(allowed)
        payload["output_guidance"] = "evidence_ids只能从allowed_evidence_ids选取，也可返回空数组；不能自行拼写不存在的编号。"

        def parse_three(data):
            if set(data) != {"support", "reason", "evidence_ids"}:
                raise ValueError("Exactly support, reason, evidence_ids are required")
            support, reason, evidence = data["support"], data["reason"], data["evidence_ids"]
            if type(support) not in (int, float) or not 0 <= support <= 1:
                raise ValueError("support must be a number between 0 and 1")
            if not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 120:
                raise ValueError("reason must contain 1 to 120 characters")
            if not isinstance(evidence, list) or len(evidence) > 5 or any(not isinstance(x, str) for x in evidence):
                raise ValueError("evidence_ids must contain at most five strings")
            if len(set(evidence)) != len(evidence) or not set(evidence) <= allowed:
                raise ValueError(f"Unknown or duplicate evidence IDs: {sorted(set(evidence) - allowed)}")
            return float(support), reason, tuple(evidence)

        def parse_attitude_data(data):
            return parse_attitude(data, allowed)

        parse = parse_attitude_data if self.attitude else parse_three
        prompt = "perception_attitude" if self.attitude else "perception"
        for attempt in range(3):
            try:
                parsed, completion = self.chat.request(prompt, payload, parse, temperature=0,
                    context={"run_id": self.run_id, "node": request.node, "round": request.current.round,
                             "schema_attempt": attempt})
                break
            except LLMValidationError as exc:
                if attempt == 2:
                    raise
                fields = "四个字段(support、reason、evidence_ids、new_stance)" if self.attitude else "三个字段"
                payload = {**payload, "validation_feedback": str(exc) + f"; evidence_ids可设为空数组。重新输出规定的{fields}的JSON。"}
        if self.attitude:
            support, reason, evidence, stance = parsed
            return PerceptionResult(support, completion.raw_json, completion.input_tokens, completion.output_tokens,
                                    reason, evidence, completion.request_id, completion.model,
                                    prompt_hash("perception_attitude"), completion.elapsed_seconds, stance)
        support, reason, evidence = parsed
        return PerceptionResult(support, completion.raw_json, completion.input_tokens, completion.output_tokens,
                                reason, evidence, completion.request_id, completion.model,
                                prompt_hash("perception"), completion.elapsed_seconds)


class ObserverPerception:
    """观察者用 LLM(可选)估计;非观察者永远按去重作者计数(local_proxy)。"""

    def __init__(self, observers, bank, llm=None):
        self.observers, self.llm = observers, llm
        self.labels = {}
        for original in bank.originals:
            for text in (original.text, *original.agree):
                self.labels[text.body] = int(original.stance)
            for text in original.disagree:
                self.labels[text.body] = -int(original.stance)

    def estimate(self, request):
        if request.node not in self.observers:
            authors = {}
            for message in sorted(request.current.messages, key=message_order):
                authors[message.author] = self.labels[message.text]
            support = (sum(stance == 1 for stance in authors.values()) / len(authors)
                       if authors else request.state.perceived_support)
            return PerceptionResult(support, json.dumps({"support": support, "source": "local_proxy"}),
                                    model="local_proxy")
        if self.llm:
            return self.llm.estimate(request)
        authors = {}
        for exposure in (*request.history, request.current):
            for message in sorted(exposure.messages, key=message_order):
                authors[message.author] = self.labels[message.text]
        support = (1 + sum(stance == 1 for stance in authors.values())) / (2 + len(authors))
        return PerceptionResult(support, json.dumps({"support": support}), model="screening_author_counts")


class ObserverSimulation(Simulation):
    pass


# ---------------------------------------------------------------- 网络 / 位置

def network_config(size, settings):
    edges = round(size * settings["mean_degree"])
    fractions = settings.get("community_fractions", (0.15, 0.20, 0.25, 0.40))
    return NetworkConfig(community_sizes=tuple(round(size * x) for x in fractions),
                         s_out=settings.get("s_out", 0.35), s_in=settings["s_in"],
                         between_weight=settings["w"], expected_edges=edges,
                         edge_range=(round(edges * 0.95), round(edges * 1.05)),
                         observer_count=settings.get("observer_count", 50))


def coefficients_from(settings):
    return Coefficients(tuple(settings["theta"]), settings["kappa"], settings["gamma"],
                        beta=settings.get("beta", 10.0))


def make_network(size, settings, seed):
    """Sample the existing edge model, conditioning each row on positive outdegree."""
    config = network_config(size, settings)
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(4), config.community_sizes)
    rng.shuffle(labels)
    out = rng.lognormal(-config.s_out ** 2 / 2, config.s_out, size)
    incoming = rng.lognormal(-config.s_in ** 2 / 2, config.s_in, size)
    weights = np.outer(out, incoming) * np.where(labels[:, None] == labels[None, :], 1.0, config.between_weight)
    np.fill_diagonal(weights, 0)
    lower, upper = 0.0, 1.0
    while (-np.expm1(-upper * weights)).sum() < config.expected_edges:
        upper *= 2
    for _ in range(45):
        middle = (lower + upper) / 2
        if (-np.expm1(-middle * weights)).sum() < config.expected_edges:
            lower = middle
        else:
            upper = middle
    probabilities = -np.expm1(-(lower + upper) / 2 * weights)
    communities = tuple(map(int, labels))
    for _ in range(config.max_attempts):
        adjacency = rng.random((size, size)) < probabilities
        empty = np.flatnonzero(~adjacency.any(axis=1))
        while len(empty):
            adjacency[empty] = rng.random((len(empty), size)) < probabilities[empty]
            empty = np.flatnonzero(~adjacency.any(axis=1))
        edge_count = int(adjacency.sum())
        if not config.edge_range[0] <= edge_count <= config.edge_range[1]:
            continue
        following = tuple(frozenset(map(int, np.flatnonzero(row))) for row in adjacency)
        if _connected(following):
            observers = _observers(communities, following, config.observer_count, Random(seed + 17))
            return Network(communities, following, observers)
    raise RuntimeError("Network constraints not reached")


def select_positions(network, profiles, k, seed, steps=5000, restarts=4, rho=1.0):
    """Matched annealing search; swaps preserve community and strength composition."""
    rng = Random(seed)
    size = len(profiles)
    adjacency = np.zeros((size, size), dtype=np.int16)
    for node, following in enumerate(network.following):
        adjacency[node, list(following)] = 1
    degrees = adjacency.sum(axis=1)
    fans = adjacency.sum(axis=0)
    baseline = np.array([profile.baseline for profile in profiles])
    boosted = rho * baseline / (1 - baseline + rho * baseline)
    groups = [sorted(i for i, label in enumerate(network.communities)
                     if label == community and i not in network.observers) for community in range(4)]
    available = sum(map(len, groups))
    quotas = [k * len(group) // available for group in groups]
    order = sorted(range(4), key=lambda i: (-(k * len(groups[i]) % available), i))
    for index in order[:k - sum(quotas)]:
        quotas[index] += 1
    reference = frozenset(node for group, quota in zip(groups, quotas) for node in rng.sample(group, quota))
    cells = [tuple(i for i in group if profiles[i].strength == strength)
             for group in groups for strength in (0.4, 0.8)]
    cells = [cell for cell in cells if 0 < len(reference.intersection(cell)) < len(cell)]
    reference_fans = float(fans[list(reference)].sum())
    reference_baseline = float(baseline[list(reference)].sum())
    reference_boosted = float(boosted[list(reference)].sum())

    def score(counts, mask):
        ordinary = ~mask
        illusion = float(np.mean(counts[ordinary] > degrees[ordinary] / 2))
        smooth = float(np.mean((counts[ordinary] / degrees[ordinary]) ** 3))
        return illusion + 0.01 * smooth

    selections = {"U0": reference}
    for branch, direction in (("TH", 1), ("TL", -1)):
        best = reference
        mask = np.zeros(size, dtype=bool)
        mask[list(reference)] = True
        best_score = score(adjacency[:, list(reference)].sum(axis=1), mask)
        for _ in range(restarts):
            current = set(reference)
            mask = np.zeros(size, dtype=bool)
            mask[list(current)] = True
            counts = adjacency[:, list(current)].sum(axis=1)
            fan_total, base_total, boosted_total = reference_fans, reference_baseline, reference_boosted
            value = score(counts, mask)
            for step in range(steps):
                cell = cells[rng.randrange(len(cells))]
                outgoing = rng.choice([i for i in cell if i in current])
                incoming = rng.choice([i for i in cell if i not in current])
                new_fans = fan_total - int(fans[outgoing]) + int(fans[incoming])
                new_base = base_total - baseline[outgoing] + baseline[incoming]
                new_boosted = boosted_total - boosted[outgoing] + boosted[incoming]
                if any(abs(new - old) > 0.024 * old for new, old in
                       ((new_fans, reference_fans), (new_base, reference_baseline),
                        (new_boosted, reference_boosted))):
                    continue
                new_counts = counts - adjacency[:, outgoing] + adjacency[:, incoming]
                mask[outgoing], mask[incoming] = False, True
                new_value = score(new_counts, mask)
                temperature = max(0.0001, 0.004 * (1 - step / steps) ** 2)
                accept = direction * (new_value - value) >= 0 or rng.random() < exp(direction * (new_value - value) / temperature)
                if accept:
                    current.remove(outgoing)
                    current.add(incoming)
                    counts, fan_total, base_total, boosted_total, value = new_counts, new_fans, new_base, new_boosted, new_value
                    if direction * (value - best_score) > 0:
                        best, best_score = frozenset(current), value
                else:
                    mask[outgoing], mask[incoming] = True, False
        selections[branch] = best
    diagnostics = {branch: asdict(seed_diagnostics(network, profiles, selected)) for branch, selected in selections.items()}
    for branch, selected in selections.items():
        diagnostics[branch]["observer_illusion"] = sum(len(network.following[i] & selected) > len(network.following[i]) / 2
                                                       for i in network.observers) / len(network.observers)
    return selections, diagnostics


def subsample_observers(network: Network, count: int, *, seed: int = 0) -> Network:
    rng = Random(seed)
    observers = sorted(rng.sample(list(network.observers), count))
    return Network(network.communities, network.following, frozenset(observers))


# ---------------------------------------------------------------- 单条件运行

def run_one(network, profiles, advocates, bank, settings, seed, branch, output=None, llm=False,
            attitude=False, private_update=False, *, nonthinking_guard=None, study=None):
    """Run one condition/branch; writes result.json + trajectory.jsonl.gz + calls.jsonl."""
    config = RunConfig(rounds=settings["rounds"], alpha=settings.get("alpha", 0.05), rho=settings["rho"],
                       advocate_stance=Stance.OPPOSE, window=settings.get("window", 2),
                       read_limit=settings.get("read_limit", 5),
                       cross_fan_comments=settings.get("cross_fan_comments", True),
                       private_update=private_update,
                       max_comments=settings.get("max_comments", 1),
                       comment_alpha=settings.get("comment_alpha", 1.0),
                       comment_beta=settings.get("comment_beta", 9.0),
                       nonobserver_perception=settings.get("nonobserver_perception", "local_proxy"))
    coefficients = coefficients_from(settings)
    metrics, diagnostic_rows = [], []
    client = audit = trajectory = None
    try:
        perception_llm = None
        if llm:
            if (output / "result.json").exists():
                return json.loads((output / "result.json").read_text(encoding="utf-8"))
            output.mkdir(parents=True, exist_ok=True)
            llm_config, key = load_settings(PROJECT / ".env")
            llm_config = study_llm_config(llm_config)
            client = open_client(llm_config, key)
            audit_path = output / "calls.jsonl"
            audit = audit_path.open("a", encoding="utf-8")
            chat = StudyChat(client, llm_config, audit, audit_path, nonthinking_guard=nonthinking_guard)
            perception_llm = StudyPerception(chat, study["topic"], study["scenario"], output.name, attitude)
            trajectory = gzip.open(output / "trajectory.partial.jsonl.gz", "wt", encoding="utf-8")
            write_record(trajectory, "manifest", {
                "network": network, "profiles": profiles, "advocates": advocates,
                "config": config, "coefficients": coefficients, "group_seed": seed, "branch": branch,
                "observer_count": len(network.observers),
                "perception_scope": f"observers use LLM; nonobservers use {config.nonobserver_perception}",
                "prompt": "perception_attitude" if attitude else "perception",
                "private_update": private_update,
                "settings": settings, "prompt_sha256": prompt_hash("perception_attitude" if attitude else "perception"),
                **study_runtime(llm_config), "llm": llm_config,
            })
        perception = ObserverPerception(network.observers, bank, perception_llm)
        simulation = ObserverSimulation(network, profiles, advocates, bank, coefficients, config,
                                        perception, RandomStreams(seed, "paired"), branch,
                                        workers=settings.get("llm_workers", 50) if llm else 1)
        for record in simulation.run():
            metric = asdict(measure(record, network, simulation.messages))
            metrics.append(metric)
            observed = [row for row in record.nodes if row.node in network.observers]
            diagnostic = {"round": record.round,
                          "active_observers": sum(bool(row.reading.read) for row in observed),
                          "mean_perceived_advocate": sum(1 - row.after.perceived_support for row in observed) / len(observed),
                          "mean_feedback_observers": sum(row.after.feedback_value for row in observed) / len(observed),
                          "messages": len(record.published),
                          "comments": sum(m.original_id is not None for m in record.published),
                          "unique_comment_authors": len({m.author for m in record.published if m.original_id is not None}),
                          "notification_count": sum(len(row.notifications) for row in record.nodes),
                          "mean_read_count": sum(len(row.reading.read) for row in record.nodes) / len(record.nodes),
                          "mean_unique_authors": sum(len({simulation.messages[mid].author for mid in row.reading.read})
                                                     for row in record.nodes) / len(record.nodes),
                          "empty_readers_all": sum(not row.reading.read for row in record.nodes)}
            if config.nonobserver_perception == "observer_mean":
                diagnostic["observer_mean_support"] = sum(row.after.perceived_support for row in observed) / len(observed)
            diagnostic_rows.append(diagnostic)
            if trajectory:
                write_record(trajectory, "round", record)
                write_record(trajectory, "metrics", metric)
                write_record(trajectory, "diagnostics", diagnostic)
                trajectory.flush()
                print(f"{output.name} round={record.round}/{config.rounds} Q={metric['perceived_majority']:.3f} "
                      f"J={metric['feed_majority']:.3f}", flush=True)
        last = min(settings.get("tail_rounds", 3), config.rounds)
        summary = {name: sum(row[name] for row in metrics[-last:]) / last for name in (
            "perceived_majority", "feed_majority", "advocate_perception_bias", "public_conformity", "opponent_silence")}
        result = {"branch": branch, "seed": seed, "size": len(profiles), "k": len(advocates),
                  "settings": settings, "tail_rounds": last, "summary": summary,
                  "metrics": metrics, "diagnostics": diagnostic_rows,
                  "seed_diagnostics": asdict(seed_diagnostics(network, profiles, advocates))}
        if output:
            output.mkdir(parents=True, exist_ok=True)
            save_json(output / "result.json", result)
            if trajectory:
                trajectory.close()
                trajectory = None
                (output / "trajectory.partial.jsonl.gz").rename(output / "trajectory.jsonl.gz")
        return result
    finally:
        for resource in (trajectory, audit, client):
            if resource:
                resource.close()


# ---------------------------------------------------------------- 统计

def holm(pvalues):
    adjusted = [0.0] * len(pvalues)
    previous = 0.0
    for rank, index in enumerate(sorted(range(len(pvalues)), key=pvalues.__getitem__)):
        previous = max(previous, min(1.0, pvalues[index] * (len(pvalues) - rank)))
        adjusted[index] = previous
    return adjusted


def _condition_values(rows, comparisons):
    conditions = sorted({cond for pair in comparisons for cond in pair})
    grouped = {}
    for row in rows:
        if row["condition"] not in conditions:
            continue
        key = (row["graph"], row["repeat"])
        grouped.setdefault(key, {})[row["condition"]] = row["summary"]["perceived_majority"]
    for key, values in grouped.items():
        if set(values) != set(conditions):
            raise ValueError(f"Group {key} lacks a condition value; pairing is incomplete")
    return grouped, conditions


def paired_condition_inference(rows, comparisons, *, repeats=10000, seed=42):
    """图内分层整组 bootstrap + 精确符号翻转 p 值 + Holm 校正。"""
    grouped, conditions = _condition_values(rows, comparisons)
    graphs = {}
    for (graph, _), values in grouped.items():
        graphs.setdefault(graph, []).append(values)
    if not graphs or any(len(groups) < 2 for groups in graphs.values()):
        raise ValueError("Each graph requires at least two complete paired groups")
    rng = Random(seed)

    def draw_means(sample):
        flat = [group for groups in sample for group in groups]
        return {cond: float(np.mean([group[cond] for group in flat])) for cond in conditions}

    observed = draw_means(list(graphs.values()))
    comparisons = [tuple(pair) for pair in comparisons]
    draws = {pair: [] for pair in comparisons}
    for _ in range(repeats):
        sample = [[rng.choice(groups) for _ in groups] for groups in graphs.values()]
        means = draw_means(sample)
        for first, second in comparisons:
            draws[(first, second)].append(means[first] - means[second])
    result = []
    for first, second in comparisons:
        differences = [group[first] - group[second] for group in grouped.values()]
        difference = float(np.mean(differences))
        null = np.array([np.dot(signs, differences) / len(differences)
                         for signs in product((-1, 1), repeat=len(differences))])
        pvalue = float(np.mean(np.abs(null) >= abs(difference) - 1e-12))
        values = sorted(draws[(first, second)])
        result.append({"conditions": [first, second], "difference": difference,
                       "ci95": [values[int(0.025 * (repeats - 1))], values[int(0.975 * (repeats - 1))]],
                       "p_value": pvalue, "paired_groups": len(grouped)})
    pvalues = [row["p_value"] for row in result]
    adjusted = holm(pvalues)
    for row, value in zip(result, adjusted):
        row["p_holm"] = value
    return {"comparisons": result, "observed_means": observed, "paired_groups": len(grouped)}


# ---------------------------------------------------------------- 预设与种子

def load_preset(path):
    preset = json.loads(Path(path).read_text(encoding="utf-8"))
    base = preset.get("base", {})
    preset["conditions"] = [
        {"name": c.get("name", str(i)), **(c.get("overrides") or {k: v for k, v in c.items() if k != "name"})}
        for i, c in enumerate(preset.get("conditions", []))]
    return base, preset


def seed_for(policy, condition_index, graph, repeat):
    """seed = base + 条件序号×stride + 图×graph_stride + 重复×repeat_stride。

    历史约定:网络类 61000 + 条件×10 + 图×1;主实验组 18000 + 图×10 + 重复×1。"""
    value = policy["base"] + condition_index * policy.get("stride", 10)
    value += graph * policy.get("graph_stride", 1)
    value += repeat * policy.get("repeat_stride", 1)
    return value


def groups_for(base, preset):
    """yield (condition, graph, repeat, group_seed) with frozen/生成策略与基线别名。"""
    conditions = preset["conditions"]
    graphs = range(preset.get("graphs", 3))
    repeats = range(preset.get("repeats", 3))
    seeds = preset.get("seeds", {})
    aliases = {c["name"]: c.get("alias") for c in conditions if c.get("alias")}
    for index, condition in enumerate(conditions):
        name = condition["name"]
        target = aliases.get(name, name)
        source_index = next(i for i, c in enumerate(conditions) if c["name"] == target) if target != name else index
        for graph, repeat in product(graphs, repeats):
            yield condition, source_index, graph, repeat, seed_for(seeds.get("group", {"base": 44000}),
                                                                   source_index, graph, repeat)


# ---------------------------------------------------------------- 命令

def cmd_run(base, preset, output, use_llm, limit):
    size = base.get("size", 1000)
    bank = load_bank(PROJECT / preset.get("bank", "experiments/2026-11-16/01_texts_50/bank.json"))[1]
    study = json.loads((PROJECT / "configs/study.json").read_text(encoding="utf-8"))
    frozen = preset.get("networks", {}).get("mode") == "frozen-main"
    frozen_dir = PROJECT / preset.get("networks", {}).get("dir", "experiments/2026-11-16/03_positions")
    rows = []
    network_cache = {}
    for condition, source_index, graph, repeat, group_seed in groups_for(base, preset):
        run_name = f"{condition['name']}-g{graph}-r{repeat}"
        if limit and limit not in run_name:
            continue
        condition_settings = {k: v for k, v in condition.items() if k not in ("name", "alias", "group_family", "label")}
        settings = {**base, **condition_settings, "observer_count": condition_settings.get("observer_count", base.get("observer_count", 50))}
        position = settings.get("position", "TH")
        # 组级缓存:同 group_family 的条件共用同一网络/画像/位置
        cache_key = (condition.get("group_family", condition["name"]), graph, repeat)
        if cache_key in network_cache:
            group = network_cache[cache_key]
        else:
            if frozen:
                prepared = json.loads((frozen_dir / f"g{graph}-r{repeat}_positions.json").read_text(encoding="utf-8"))
                network = load_network(frozen_dir / f"network-{graph}.json")
                profiles = tuple(Profile(**row) for row in prepared["profiles"])
                positions = {k: frozenset(v) for k, v in prepared["positions"].items()}
            else:
                nseed = seed_for(preset.get("seeds", {}).get("network", {"base": 41000}), source_index, graph, repeat)
                network = make_network(size, settings, nseed)
                profiles = draw_profiles(size, Random(seed_for(preset.get("seeds", {}).get("profiles", {"base": 42000}),
                                                               source_index, graph, repeat)))
                pseed = seed_for(preset.get("seeds", {}).get("position", {"base": 43000}), source_index, graph, repeat)
                positions, diagnostics = select_positions(network, profiles, round(size * settings.get("fraction", 0.2)),
                                                          pseed, steps=settings.get("search_steps", 5000),
                                                          restarts=settings.get("search_restarts", 4),
                                                          rho=settings.get("rho", 1.0))
            if settings.get("observer_count", 50) != len(network.observers):
                network = subsample_observers(network, settings["observer_count"], seed=20261122 + graph * 10 + repeat)
            group = {"network": network, "profiles": profiles, "positions": positions}
            network_cache[cache_key] = group
        output_dir = output / run_name
        if (output_dir / "result.json").exists():
            print(f"skip {run_name} (exists)")
            row = json.loads((output_dir / "result.json").read_text(encoding="utf-8"))
        else:
            print(f"run {run_name}")
            row = run_one(group["network"], group["profiles"], group["positions"][position], bank, settings,
                          group_seed, position, output_dir, llm=use_llm,
                          attitude=settings.get("attitude", False), private_update=settings.get("private_update", False),
                          study=study)
        rows.append({"condition": condition["name"], "graph": graph, "repeat": repeat, **row})
    save_json(output / "rows.json", {"preset": str(preset_path), "runs": len(rows), "rows": rows})
    return rows


def cmd_analyze(base, preset, results_dir):
    rows = json.loads((results_dir / "rows.json").read_text(encoding="utf-8"))["rows"]
    tail = preset.get("tail_rounds", base.get("tail_rounds", 3))
    summaries = {}
    for row in rows:
        metrics = row["metrics"]
        last = min(tail, len(metrics))
        summaries.setdefault(row["condition"], {})[f"g{row['graph']}-r{row['repeat']}"] = {
            name: sum(m[name] for m in metrics[-last:]) / last
            for name in ("perceived_majority", "feed_majority", "public_conformity", "opponent_silence")}
    comparisons = preset.get("analysis", {}).get("comparisons")
    if not comparisons:
        pairs = sorted(summaries)
        comparisons = [[pairs[0], b] for b in pairs[1:]]
    inference = paired_condition_inference(rows, comparisons,
                                           repeats=preset.get("analysis", {}).get("bootstrap", 10000),
                                           seed=preset.get("analysis", {}).get("seed", 42))
    out = {"conditions": {name: {"means": {key: float(np.mean([v[key] for v in groups.values()])) for key in
                                           ("perceived_majority", "feed_majority", "public_conformity", "opponent_silence")},
                                  "groups": groups}
                          for name, groups in summaries.items()},
           "inference": inference, "tail_rounds": tail, "n_runs": len(rows)}
    save_json(results_dir / "results.json", out)
    with (results_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["condition", "Q", "J", "C", "S"])
        for name, data in summaries.items():
            means = {key: float(np.mean([v[key] for v in data.values()])) for key in
                     ("perceived_majority", "feed_majority", "public_conformity", "opponent_silence")}
            writer.writerow([name, *[round(means[k] * 100, 2) for k in
                                     ("perceived_majority", "feed_majority", "public_conformity", "opponent_silence")]])
    print(json.dumps(out["inference"], ensure_ascii=False, indent=2))
    return out


def main():
    parser = argparse.ArgumentParser(description="单一配置驱动的多数幻觉实验运行器")
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run", help="按预设运行实验")
    run_parser.add_argument("preset", help="configs/experiments/*.json 预设路径")
    run_parser.add_argument("--output", type=Path, help="结果目录(默认 experiments/<预设名>)")
    run_parser.add_argument("--llm", action="store_true", help="观察者使用真实 LLM(需要 .env);默认本地计数")
    run_parser.add_argument("--limit", help="只跑匹配该子串的运行(如 G2-g0)")
    analyze_parser = sub.add_parser("analyze", help="汇总与统计推断")
    analyze_parser.add_argument("preset")
    analyze_parser.add_argument("results_dir", type=Path)
    args = parser.parse_args()
    base, preset = load_preset(args.preset)
    if args.command == "run":
        global preset_path
        preset_path = Path(args.preset)
        output = args.output or (PROJECT / "experiments" / preset.get("output", Path(args.preset).stem))
        cmd_run(base, preset, output, args.llm, args.limit)
    else:
        cmd_analyze(base, preset, args.results_dir)


if __name__ == "__main__":
    main()
