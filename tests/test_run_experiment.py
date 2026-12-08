"""scripts/run_experiment.py 的测试:预设有效性、种子策略、离线端到端冒烟。"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(PROJECT))

from scripts import run_experiment as runner
from majority.models import RunConfig, Stance


class PresetValidityTests(unittest.TestCase):
    def test_all_presets_load_with_valid_conditions(self):
        presets = sorted((PROJECT / "configs/experiments").glob("*.json"))
        self.assertGreaterEqual(len(presets), 10)
        for path in presets:
            with self.subTest(preset=path.stem):
                base, preset = runner.load_preset(path)
                conditions = preset["conditions"]
                self.assertTrue(conditions, "conditions must not be empty")
                names = [c["name"] for c in conditions]
                self.assertEqual(len(names), len(set(names)), "duplicate condition names")
                comparisons = preset.get("analysis", {}).get("comparisons", [])
                for pair in comparisons:
                    for name in pair:
                        self.assertIn(name, names, f"{name} missing from conditions")
                for condition in conditions:
                    if condition.get("alias"):
                        self.assertIn(condition["alias"], names, "alias target missing")
                # 每个条件合并 base 后应能构造 RunConfig
                for condition in conditions[:3]:
                    settings = {**base, **{k: v for k, v in condition.items()
                                           if k not in ("name", "alias", "group_family", "label")}}
                    config = RunConfig.from_mapping({k: v for k, v in settings.items()
                                                     if k in RunConfig.__dataclass_fields__})
                    self.assertGreaterEqual(config.rounds, 1)

    def test_seed_policy(self):
        policy = {"base": 61000, "stride": 10, "per": "condition_graph"}
        self.assertEqual(runner.seed_for(policy, 2, 1, 0), 61021)
        policy = {"base": 18000, "stride": 0, "graph_stride": 10, "repeat_stride": 1, "per": "graph_repeat"}
        self.assertEqual(runner.seed_for(policy, 0, 2, 1), 18021)

    def test_from_mapping_stance_string(self):
        config = RunConfig.from_mapping({"advocate_stance": "oppose", "rounds": 10})
        self.assertEqual(config.advocate_stance, Stance.OPPOSE)
        self.assertEqual(config.rounds, 10)
        # 未知键忽略
        config = RunConfig.from_mapping({"label": "x", "read_limit": 11})
        self.assertEqual(config.read_limit, 11)


class OfflineSmokeTests(unittest.TestCase):
    def test_offline_run_and_analyze_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            preset_path = tmp / "smoke.json"
            preset = {
                "description": "smoke",
                "networks": {"mode": "generate"},
                "bank": "experiments/2026-11-16/01_texts_50/bank.json",
                "graphs": 1, "repeats": 3,
                "seeds": {"network": {"base": 41000, "stride": 10, "per": "condition_graph"},
                          "profiles": {"base": 42000, "stride": 10, "per": "condition_graph_repeat"},
                          "position": {"base": 43000, "stride": 10, "per": "condition_graph_repeat"},
                          "group": {"base": 44000, "stride": 10, "per": "condition_graph_repeat"}},
                "conditions": [{"name": "S0"}, {"name": "S1", "gamma": 2.0}],
                "analysis": {"comparisons": [["S0", "S1"]], "paired": True, "bootstrap": 100, "seed": 42},
                "base": {"size": 100, "mean_degree": 8, "s_out": 0.35, "s_in": 1.0, "w": 0.2,
                         "fraction": 0.2, "rho": 6, "kappa": 0.5, "gamma": 1, "theta": [1, 0, -1, 0],
                         "rounds": 2, "llm_workers": 1, "tail_rounds": 2, "window": 2, "read_limit": 5,
                         "cross_fan_comments": True, "community_fractions": [0.15, 0.2, 0.25, 0.4],
                         "observer_count": 8, "alpha": 0.05, "beta": 10, "max_comments": 1,
                         "comment_alpha": 1.0, "comment_beta": 9.0, "nonobserver_perception": "local_proxy"},
            }
            preset_path.write_text(json.dumps(preset, ensure_ascii=False), encoding="utf-8")
            with patch.object(runner, "preset_path", preset_path):
                base, loaded = runner.load_preset(preset_path)
                output = tmp / "out"
                runner.cmd_run(base, loaded, output, use_llm=False, limit=None)
                rows = json.loads((output / "rows.json").read_text(encoding="utf-8"))["rows"]
                self.assertEqual(len(rows), 6, "2 conditions × 3 groups")
                for row in rows:
                    self.assertEqual(len(row["metrics"]), 2)
                    for name in ("perceived_majority", "feed_majority"):
                        self.assertIn(name, row["summary"])
                result = runner.cmd_analyze(base, loaded, output)
                inference = result["inference"]["comparisons"]
                self.assertEqual(len(inference), 1)
                self.assertEqual(inference[0]["conditions"], ["S0", "S1"])
                self.assertIn("p_holm", inference[0])


if __name__ == "__main__":
    unittest.main()
