import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from pathlib import Path

from majority.models import RunConfig
from scripts.ext_common import (check_archived_protocol, holm, load_frozen_group,
                                paired_condition_inference, subsample_observers,
                                unpaired_condition_inference)
from scripts.majority_study import coefficients_from
from scripts.ext_newvars_v2 import group_for, strength_profiles, FAMILY_BASELINES


def rows(condition, value):
    return [{"condition": condition, "graph": g, "repeat": r,
             "summary": {"perceived_majority": value},
             "metrics": [{"perceived_majority": value} for _ in range(10)]}
            for g in range(3) for r in range(3)]


class ExtensionSettingsTests(unittest.TestCase):
    def test_coefficients_beta_from_settings(self):
        base = {"theta": [1, 0, -1, 0], "kappa": 0.5, "gamma": 1}
        self.assertEqual(coefficients_from(base).beta, 10.0)          # 缺省回退
        self.assertEqual(coefficients_from({**base, "beta": 50}).beta, 50.0)
        self.assertEqual(coefficients_from({**base, "beta": 0}).beta, 0.0)

    def test_alpha_default_unchanged(self):
        self.assertEqual(RunConfig(rounds=10, alpha=0.05).alpha, 0.05)
        self.assertEqual(RunConfig(rounds=10).alpha, 0.05)

    def test_observer_screening_subset_is_deterministic_and_preserves_topology(self):
        full = load_frozen_group(0, 0)["network"]
        reduced_a = subsample_observers(full, 20, seed=123)
        reduced_b = subsample_observers(full, 20, seed=123)
        self.assertEqual(len(reduced_a.observers), 20)
        self.assertEqual(reduced_a.observers, reduced_b.observers)
        self.assertTrue(reduced_a.observers <= full.observers)
        self.assertEqual(reduced_a.communities, full.communities)
        self.assertEqual(reduced_a.following, full.following)
        self.assertEqual(subsample_observers(full, 50).observers, full.observers)
        self.assertEqual(len(subsample_observers(full, 36, seed=456).observers), 36)

    def test_strength_intervention_preserves_frozen_environment_and_is_nested(self):
        base = group_for('G1', 0, 0)
        groups = [group_for(name, 0, 0) for name in ('SF25', 'SF50', 'SF75', 'SF100')]
        previous = set()
        for group, fraction in zip(groups, (.25, .5, .75, 1.0)):
            self.assertEqual(group['network'], base['network'])
            self.assertEqual(group['advocates'], base['advocates'])
            self.assertEqual(group['seed'], base['seed'])
            self.assertEqual([p.baseline for p in group['profiles']],
                             [p.baseline for p in base['profiles']])
            strong = {i for i, p in enumerate(group['profiles']) if p.strength == .8}
            self.assertEqual(len(strong), round(1000 * fraction))
            self.assertTrue(previous <= strong)
            previous = strong
        self.assertEqual(groups[1]['profiles'], base['profiles'])
        self.assertEqual(strength_profiles(base['profiles'], .5, 123), base['profiles'])

    def test_new_variable_baselines_match_the_changed_dimension(self):
        from scripts.ext_newvars_v2 import settings_for, CONDITIONS
        fields = {'gamma': ['gamma'], 's_out': ['s_out'], 'mean_degree': ['mean_degree'],
                  'window': ['window'], 'read_limit': ['read_limit'],
                  'max_comments': ['max_comments'], 'comment_share': ['comment_alpha', 'comment_beta'],
                  'strong_fraction': ['strong_fraction'],
                  'cross_fan_comments': ['cross_fan_comments'],
                  'community_fractions': ['community_fractions']}
        for name, condition in CONDITIONS.items():
            family = condition['family']
            base = settings_for(FAMILY_BASELINES[family])
            changed = settings_for(name)
            for key in fields[family]:
                base.pop(key, None)
                changed.pop(key, None)
            self.assertEqual(base, changed, name)

    def test_gateway_balance_failure_is_actionable_redacted_and_closes_client(self):
        from scripts.ext_newvars_v2 import require_gateway
        class NoBalance(Exception):
            status_code = 402
        request = Mock(side_effect=NoBalance('provider detail with sensitive content'))
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=request)),
                                 close=Mock())
        with patch('scripts.ext_newvars_v2.load_settings', return_value=(SimpleNamespace(model='deepseek-v4-flash'), 'local-test-key')):
            with patch('scripts.ext_newvars_v2.open_client', return_value=client):
                with self.assertRaisesRegex(RuntimeError, 'HTTP 402.*no experiment jobs started') as caught:
                    require_gateway()
        self.assertNotIn('local-test-key', str(caught.exception))
        self.assertNotIn('sensitive content', str(caught.exception))
        self.assertEqual(request.call_count, 1)
        client.close.assert_called_once()


class InferenceTests(unittest.TestCase):
    def test_paired_inference_matches_sign_flip(self):
        data = rows("A", 0.4) + rows("B", 0.1)
        out = paired_condition_inference(data, [["A", "B"]])   # 列表形式比较对（真实脚本用法）
        self.assertAlmostEqual(out["comparisons"][0]["difference"], 0.3)
        self.assertAlmostEqual(out["comparisons"][0]["p_value"], 2 / 512)
        self.assertAlmostEqual(out["comparisons"][0]["p_holm"], 2 / 512)
        self.assertTrue(out["paired"])

    def test_paired_inference_rejects_unmatched_group(self):
        data = rows("A", 0.4) + rows("B", 0.1)
        data[0] = {**data[0], "graph": 9}
        with self.assertRaises(ValueError):
            paired_condition_inference(data, [("A", "B")])

    def test_unpaired_inference_difference(self):
        data = rows("A", 0.5) + rows("B", 0.1)
        out = unpaired_condition_inference(data, [("A", "B")])
        self.assertAlmostEqual(out["comparisons"][0]["difference"], 0.4, places=6)
        self.assertFalse(out["paired"])

    def test_unpaired_inference_requires_three_graphs(self):
        data = rows("A", 0.5) + rows("B", 0.1)
        data[0] = {**data[0], "graph": 9}
        with self.assertRaises(AssertionError):
            unpaired_condition_inference(data, [("A", "B")])

    def test_holm_order(self):
        self.assertEqual(holm([0.01, 0.03, 0.9]), [0.03, 0.06, 0.9])
        self.assertEqual(holm([0.01]), [0.01])

    def test_archived_feedback_retains_historical_runner(self):
        project = Path(__file__).resolve().parents[1]
        path = project / "experiments/2026-11-20-ext-feedback/protocol.json"
        protocol = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(protocol["runner_sha256"],
                         "ca57639a9d1576a3eb9295414e6d337708f2ffa3654ea136526c6f61d2b4a004")
        check_archived_protocol(protocol, {**protocol, "runner_sha256": "new"})
        with self.assertRaises(ValueError):
            check_archived_protocol(protocol, {**protocol, "new_runs": 36})


if __name__ == "__main__":
    unittest.main()
