"""Checks for the public GRPO training-data export."""

import importlib.util
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "export_training_data.py"
SPEC = importlib.util.spec_from_file_location("export_training_data", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class TrainingDataExportTests(unittest.TestCase):
    def test_non_training_records_are_rejected(self):
        source = {
            "id": "one", "text": "Question", "gold_answer": "42", "split": "train",
            "metadata": {"function_graph": {}, "verification_graph": {}},
        }
        self.assertEqual(MODULE.training_row(source), source)
        self.assertEqual(MODULE.training_row({**source, "gold_answer": 0})["gold_answer"], 0)
        for split in ("locked_test", "test", "validation", "", None):
            with self.subTest(split=split), self.assertRaisesRegex(ValueError, "non-training"):
                MODULE.training_row({**source, "split": split})
        for flag in ({"do_not_train": True}, {"locked_evaluation": True}):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "non-training"):
                MODULE.training_row({**source, "metadata": {**source["metadata"], **flag}})
        with self.assertRaisesRegex(ValueError, "non-training"):
            MODULE.training_row({**source, "do_not_train": True})

    def test_training_verifier_is_retained_but_audit_code_removed(self):
        private_spec = {"tests": [{"expected": 42}], "mutant_code": "not for release"}
        source = {
            "id": "one", "text": "Question", "gold_answer": "42",
            "reference_solution": "not for release",
            "metadata": {
                "function_graph": {"nodes": []},
                "verification_graph": {"nodes": [{"verification_spec": private_spec}]},
                "verifier_implementations": {"main": {"reference_code": "not for release"}},
                "verifier_annotation": {"reference_code": "not for release"},
                "verifier_execution_audit": {"message": "not for release"},
            },
        }
        result = MODULE.training_row(source)
        self.assertEqual(result["gold_answer"], "42")
        self.assertNotIn("reference_solution", result)
        spec = result["metadata"]["verification_graph"]["nodes"][0]["verification_spec"]
        self.assertEqual(spec, {"tests": [{"expected": 42}]})
        self.assertNotIn("verifier_implementations", result["metadata"])
        self.assertIn("verifier_implementations", source["metadata"])
        self.assertNotIn("verifier_annotation", result["metadata"])
        self.assertNotIn("verifier_execution_audit", result["metadata"])


if __name__ == "__main__":
    unittest.main()
