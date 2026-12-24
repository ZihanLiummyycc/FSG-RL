import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.compare_sampled_grpo import compare_problem_views, load_problem_views


class SampledComparisonTests(unittest.TestCase):
    def test_paired_report_uses_serialized_counts_and_legacy_token_lists(self):
        row = {
            "problem": {"id": "p1"},
            "rollout_records": [
                {"rollout": {"completion_token_count": 6}},
                {"rollout": {"completion_token_ids": [1, 2]}, "reward": {"final_reward": 1}},
            ],
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / "trajectories.jsonl"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            views = load_problem_views(path)
        report = compare_problem_views(views, views, baseline_label="a", candidate_label="b")
        self.assertEqual(report["problems"], 1)
        self.assertEqual(report["k"], 2)
        self.assertEqual(report["baseline"]["mean_completion_tokens"], 4)
        self.assertEqual(report["baseline"]["final_pass_at_k"], 1.0)
        self.assertNotIn("17-problem", report["selection_warning"])

    def test_rejects_empty_or_incomparable_samples(self):
        one = {"p1": {"rollouts": [{}]}}
        two = {"p1": {"rollouts": [{}, {}]}}
        for baseline, candidate in (({}, {}), (one, {}), (one, two)):
            with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                compare_problem_views(baseline, candidate, baseline_label="a", candidate_label="b")
