from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fsg_rl.datasets import DatasetError, load_dataset, read_jsonl, write_jsonl
from scripts.train_sft import _load_records


class DatasetTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "rows.jsonl"
        self.config = {"dataset": {"algorithm_problem_dataset_path": str(self.path)}}

    def test_only_optional_checkpoints_can_be_absent(self):
        with self.assertRaises(FileNotFoundError):
            read_jsonl(self.path)
        self.assertEqual(read_jsonl(self.path, missing_ok=True), [])

    def test_corrupt_checkpoints_report_the_line(self):
        for invalid in ("[]", "{"):
            with self.subTest(invalid=invalid):
                self.path.write_text('{}\n\n' + invalid, encoding="utf-8")
                with self.assertRaisesRegex(DatasetError, "rows.jsonl:3"):
                    read_jsonl(self.path, missing_ok=True)

    def test_failed_write_preserves_previous_checkpoint(self):
        path = self.path.parent / "checkpoints" / "rows.jsonl"
        records = [{"text": "二加二"}]
        write_jsonl(path, records)
        with self.assertRaises(TypeError):
            write_jsonl(path, [{"partial": 1}, {"invalid": object()}])
        self.assertEqual(read_jsonl(path), records)
        self.assertEqual(list(path.parent.iterdir()), [path])

    def test_locked_records_are_rejected_only_for_training(self):
        for marker in (
            {"split": "locked_test"},
            {"split": "locked_test_candidate"},
            {"do_not_train": True},
            {"metadata": {"do_not_train": True}},
            {"metadata": {"locked_evaluation": True}},
        ):
            with self.subTest(marker=marker):
                write_jsonl(self.path, [{"text": "1+1?", "answer": 2, **marker}])
                with self.assertRaisesRegex(DatasetError, "evaluation-only"):
                    load_dataset(self.config, for_training=True)
                self.assertEqual(load_dataset(self.config)[0].gold_answer, "2")
                with self.assertRaisesRegex(DatasetError, "evaluation-only"):
                    _load_records([self.path], for_training=True)
                self.assertEqual(len(_load_records([self.path])), 1)

    def test_training_checks_only_selected_records(self):
        write_jsonl(self.path, [
            {"split": "test", "do_not_train": True, "text": "Public question"},
            {"text": "Reserved", "do_not_train": True, "answer": 1},
            {"text": "1+1?", "answer": 2, "do_not_train": False},
            {"text": "Reserved", "metadata": {"do_not_train": True}, "answer": 3},
        ])
        self.config["dataset"].update(split="train", offset=1, limit=1)
        problems = load_dataset(self.config, for_training=True)
        self.assertEqual([problem.id for problem in problems], ["problem-2"])
