import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from scripts import train_sft


class TrainSftTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        config = root / "sft.json"
        config.write_text(json.dumps({
            "sft_data": {"train_files": ["rows.jsonl"]},
            "training": {"seed": 123, "output_dir": "run", "epochs": 2},
        }), encoding="utf-8")
        (root / "rows.jsonl").write_text('{"messages": []}\n', encoding="utf-8")
        self.output = root / "run"
        self.output.mkdir()
        self.argv = ["train_sft.py", "--config", str(config)]

    def test_existing_outputs_stop_training_before_model_load(self):
        for name in ("epoch-2", "final", "trainer_state.json"):
            with self.subTest(name=name):
                path = self.output / name
                if name.endswith(".json"):
                    path.write_text("previous", encoding="utf-8")
                else:
                    path.mkdir()
                with (
                    patch("sys.argv", self.argv),
                    patch.object(train_sft, "TransformersPolicy") as policy,
                    self.assertRaisesRegex(FileExistsError, name),
                ):
                    train_sft.main()
                policy.assert_not_called()
                if path.is_file():
                    self.assertEqual(path.read_text(encoding="utf-8"), "previous")
                    path.unlink()
                else:
                    path.rmdir()

    def test_checkpoint_creation_cannot_replace_a_late_writer(self):
        policy = Mock()
        path = self.output / "final"
        train_sft._save_checkpoint(policy, path)
        with self.assertRaises(FileExistsError):
            train_sft._save_checkpoint(policy, path)
        policy.model.save_pretrained.assert_called_once()

    def test_dry_run_seeds_before_initializing_policy_without_writing(self):
        torch = Mock()
        torch.cuda.is_available.return_value = True
        existing = self.output / "trainer_state.json"
        existing.write_text("previous", encoding="utf-8")

        def make_policy(config, *, trainable):
            torch.manual_seed.assert_called_once_with(123)
            torch.cuda.manual_seed_all.assert_called_once_with(123)
            return Mock()

        with (
            patch("sys.argv", [*self.argv, "--dry-run"]),
            patch.dict("sys.modules", {"torch": torch}),
            patch.object(train_sft, "TransformersPolicy", side_effect=make_policy) as policy,
            patch.object(train_sft, "_encode_records", return_value=([{}], 0)),
        ):
            train_sft.main()
        policy.assert_called_once()
        self.assertEqual(list(self.output.iterdir()), [existing])
        self.assertEqual(existing.read_text(encoding="utf-8"), "previous")
