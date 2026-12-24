"""Publication-boundary tests for the locked evaluation exporter."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "export_public_eval.py"
SPEC = importlib.util.spec_from_file_location("export_public_eval", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class PublicEvalExportTests(unittest.TestCase):
    def test_export_requires_unique_locked_questions_and_never_overwrites(self):
        rows = [
            {
                "id": f"omni_math_{i}" if i < 80 else f"medium_{i}",
                "text": "Question", "split": "locked_test", "gold_answer": "42",
                "metadata": {"do_not_train": True, "function_graph": {"nodes": []}},
            }
            for i in range(400)
        ]
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "locked.jsonl"
            output = Path(directory) / "public.jsonl"
            source.write_text("".join(json.dumps(row) + "\n" for row in rows))
            report = MODULE.export(source, output)
            self.assertEqual(report["family_counts"], {"medium": 320, "omni": 80})
            self.assertNotIn("gold_answer", output.read_text())
            with self.assertRaises(FileExistsError):
                MODULE.export(source, output)
            source.write_text(json.dumps(rows[0]) + "\n")
            with self.assertRaisesRegex(ValueError, "400 unique"):
                MODULE.export(source, Path(directory) / "incomplete.jsonl")

    def test_private_fields_are_excluded(self):
        source = {
            "id": "omni_math_example", "text": "Question", "source": "omni",
            "difficulty": 3, "split": "locked_test", "gold_answer": "42",
            "metadata": {
                "do_not_train": True,
                "function_graph": {"nodes": [{"id": "main"}], "edges": []},
                "verification_graph": {"tests": ["secret"]},
                "verifier_annotation": {"reference_code": "secret"},
            },
        }
        result = MODULE.public_row(source)
        self.assertEqual(result["function_graph"]["nodes"][0]["id"], "main")
        self.assertNotIn("gold_answer", result)
        self.assertNotIn("verification_graph", str(result))
        self.assertNotIn("secret", str(result))
        for field in ("source", "difficulty"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "scalar"):
                MODULE.public_row({**source, field: {"gold_answer": "42"}})

    def test_private_key_inside_public_graph_is_rejected(self):
        source = {
            "id": "omni_math_example", "text": "Question", "split": "locked_test",
            "metadata": {
                "do_not_train": True,
                "function_graph": {"nodes": [{"id": "main", "target_call": "secret"}]},
            },
        }
        with self.assertRaisesRegex(ValueError, "Private graph keys"):
            MODULE.public_row(source)

    def test_nested_private_verifier_and_solution_fields_are_rejected(self):
        for key in (
            "expected_value", "expected_values", "formula", "values",
            "reference_code", "mutant_code", "reference_solution", "tagged_solution",
            "verifier_implementations",
        ):
            graph = {"nodes": [{"verification_spec": {key: None}}]}
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                MODULE.check_public_graph(graph)


if __name__ == "__main__":
    unittest.main()
