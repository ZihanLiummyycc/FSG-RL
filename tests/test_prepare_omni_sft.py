from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fsg_rl.datasets import write_jsonl
from fsg_rl.sft_data import canonicalize_omni_record, deterministic_stratified_sample
from scripts import prepare_omni_sft


class PrepareOmniSftTests(unittest.TestCase):
    def test_resume_rejects_a_holdout_record_before_replacing_the_split(self):
        rows = [
            {"problem": problem, "solution": "Example", "answer": "1"}
            for problem in ("abc", "hello")
        ]
        records = [canonicalize_omni_record(row) for row in rows]
        self.assertEqual(records[0]["id"], "omni_math_ba7816bf8f01cfea")
        _, holdout = deterministic_stratified_sample(records, 0.5, 42)
        datasets = SimpleNamespace(load_dataset=lambda *args, **kwargs: rows)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            write_jsonl(root / "omni_teacher_master.jsonl", holdout)
            previous = root / "omni_holdout_80pct.jsonl"
            previous.write_text("previous\n", encoding="utf-8")
            argv = [
                "prepare_omni_sft.py", "--output-dir", directory,
                "--fraction", "0.5", "--sample-only",
            ]
            with patch.dict("sys.modules", datasets=datasets), patch("sys.argv", argv):
                with self.assertRaisesRegex(ValueError, "outside the current sample"):
                    prepare_omni_sft.main()
            self.assertEqual(previous.read_text(encoding="utf-8"), "previous\n")
