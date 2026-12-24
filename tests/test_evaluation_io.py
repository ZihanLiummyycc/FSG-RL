import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fsg_rl.datasets import read_jsonl, write_jsonl
from fsg_rl.evaluation_io import check_resume, saved_rows
from fsg_rl.rollout import PolicyGeneration
from fsg_rl.schemas import PolicyRollout
from scripts import evaluate_autonomous_decomposition as decomposition
from scripts import evaluate_question_only as question_only


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.public = self.root / "public.jsonl"
        self.private = self.root / "private.jsonl"
        self.row = {"id": "p", "text": "Question"}
        self.graph = {
            "problem_id": "p", "edges": [],
            "nodes": [{
                "id": "main", "name": "main", "question": "Answer", "signature": "main()",
                "expected_output_type": "final_answer", "verification_spec": {},
            }],
        }
        write_jsonl(self.public, [self.row])
        write_jsonl(self.private, [{**self.row, "gold_answer": "42", "function_graph": self.graph}])

    def test_stray_results_and_wrong_conditions_are_rejected(self):
        result = self.root / "solve_results_generated.jsonl"
        write_jsonl(result, [{"id": "p", "condition": "annotated"}])
        with self.assertRaisesRegex(ValueError, "no matching settings"):
            check_resume(self.root / "settings.json", {}, [result], resume=True)
        with self.assertRaisesRegex(ValueError, "condition mismatch"):
            saved_rows(result, ["p"], condition="generated")
        write_jsonl(result, [{"id": "p", "status": "error"}] * 2)
        with self.assertRaisesRegex(ValueError, "duplicate result ID"):
            saved_rows(result, ["p"], retry_errors=True)

    @patch("builtins.print")
    @patch.object(question_only, "TransformersPolicy")
    @patch("importlib.util.find_spec", return_value=object())
    def test_question_only_resume_checks_input_and_revision(self, _find, policy, _print):
        args = [
            "evaluate", "--data", str(self.private), "--limit", "1", "--base-model", "base",
            "--adapter", "test=adapter", "--output-dir", str(self.root),
        ]
        model = policy.return_value
        model.rollout_config = {}
        model.generate_messages.return_value = PolicyGeneration("42", "", "mock", 0.0, [], [])
        with patch("sys.argv", args):
            question_only.main()
            with self.assertRaises(FileExistsError):
                question_only.main()
        self.assertNotIn("42", str(model.generate_messages.call_args))
        args.append("--resume")
        with patch("sys.argv", args):
            question_only.main()
        policy.assert_called_once()
        with patch("sys.argv", args + ["--adapter-revision", "other"]):
            with self.assertRaisesRegex(ValueError, "inputs changed"):
                question_only.main()
        write_jsonl(self.private, [{**self.row, "gold_answer": "100"}])
        with patch("sys.argv", args), self.assertRaisesRegex(ValueError, "inputs changed"):
            question_only.main()

    @patch("builtins.print")
    @patch.object(decomposition, "release_memory")
    @patch.object(decomposition, "TransformersPolicy")
    @patch("importlib.util.find_spec", return_value=object())
    def test_public_graphs_require_matching_private_questions(self, _find, policy, _release, _print):
        common = ["evaluate", "--limit", "1", "--solver-adapter", "adapter"]
        generate = common + ["--stage", "generate", "--data", str(self.public), "--output-dir", str(self.root)]
        solve = common + [
            "--stage", "solve", "--data", str(self.private), "--graphs-dir", str(self.root),
            "--output-dir", str(self.root / "solve"),
        ]
        model = policy.return_value
        model.generate_messages.return_value = PolicyGeneration(json.dumps(self.graph), "", "mock", 0.0, [], [])
        model.rollout.return_value = PolicyRollout("p", "")
        with patch("sys.argv", generate):
            decomposition.main()
        with patch("sys.argv", solve):
            decomposition.main()
        self.assertEqual(model.rollout.call_count, 2)
        self.assertIsNone(model.rollout.call_args.args[0].gold_answer)
        path = self.root / "graph_results.jsonl"
        graph = read_jsonl(path)[0]
        self.assertEqual(graph["text"], self.row["text"])
        for change in ({"text": "Other question"}, {"id": "other"}):
            write_jsonl(path, [{**graph, **change}])
            with patch("sys.argv", solve + ["--resume"]), self.assertRaisesRegex(ValueError, "differ"):
                decomposition.main()
