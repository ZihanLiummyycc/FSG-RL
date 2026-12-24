from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import main as pipeline
from fsg_rl.distributed_training import (
    DistributedContext,
    merge_distributed_summaries,
    ranked_path,
    shard_indexed,
)
from fsg_rl.grpo import GRPOTrainer


class DistributedTrainingTests(unittest.TestCase):
    def test_training_refuses_existing_merged_and_rank_outputs_before_loading_data(self):
        context = DistributedContext(True, 1, 1, 2)
        with TemporaryDirectory() as directory:
            for name in ("trajectories.jsonl", "summary.json"):
                base = Path(directory) / name
                for existing in (base, ranked_path(base, 1)):
                    with self.subTest(path=existing):
                        existing.write_text("previous run", encoding="utf-8")
                        config = {
                            "dataset": {"algorithm_problem_dataset_path": "unused.jsonl"},
                            "policy": {"backend": "transformers", "model_name_or_path": "model"},
                            "rollout": {"num_rollouts": 2},
                            "decomposition": {"backend": "dataset"},
                            "output": {
                                "trajectory_path": str(Path(directory) / "trajectories.jsonl"),
                                "summary_path": str(Path(directory) / "summary.json"),
                            },
                        }
                        with (
                            patch("sys.argv", ["main.py", "--config", "config.json", "--mode", "train"]),
                            patch.object(pipeline, "load_config", return_value=config),
                            patch.object(pipeline, "initialize_distributed", return_value=context),
                            patch.object(pipeline, "finalize_distributed"),
                            patch.object(pipeline, "load_dataset") as load,
                            self.assertRaisesRegex(FileExistsError, "existing output"),
                        ):
                            pipeline.main()
                        load.assert_not_called()
                        self.assertEqual(existing.read_text(encoding="utf-8"), "previous run")
                        existing.unlink()

    def test_inference_preserves_training_outputs(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "previous"
            path.write_text("saved", encoding="utf-8")
            for key in ("trajectory_path", "summary_path"):
                with self.subTest(key=key), patch.object(pipeline, "validate_config"):
                    with self.assertRaises(FileExistsError):
                        pipeline.run({"output": {key: str(path)}}, "inference")
                    self.assertEqual(path.read_text(encoding="utf-8"), "saved")

    def test_empty_training_shard_fails_before_model_loading(self):
        with (
            patch.object(pipeline, "validate_config"),
            patch.object(pipeline, "load_dataset", return_value=[object()]),
            self.assertRaisesRegex(ValueError, "one problem per worker"),
        ):
            pipeline.run({}, "train", DistributedContext(True, 0, 0, 2))

    def test_two_way_shard_uses_all_866_rows(self):
        values = list(range(866))
        shards = []
        for rank in range(2):
            local, dropped = shard_indexed(
                values,
                DistributedContext(True, rank, rank, 2),
            )
            shards.extend(index for index, _ in local)
            self.assertEqual(len(local), 433)
            self.assertEqual(dropped, [])
        self.assertEqual(sorted(shards), list(range(866)))

    def test_six_way_shard_drops_only_remainder(self):
        values = list(range(866))
        shards = []
        dropped = None
        for rank in range(6):
            local, local_dropped = shard_indexed(
                values,
                DistributedContext(True, rank, rank, 6),
            )
            shards.extend(index for index, _ in local)
            dropped = local_dropped
            self.assertEqual(len(local), 144)
        self.assertEqual(sorted(shards), list(range(864)))
        self.assertEqual(dropped, [864, 865])

    def test_ranked_path_preserves_suffix(self):
        self.assertEqual(
            ranked_path(Path("/tmp/trajectories.jsonl"), 3),
            Path("/tmp/trajectories.rank-3.jsonl"),
        )

    def test_summary_merge_is_problem_weighted(self):
        merged = merge_distributed_summaries(
            [
                {
                    "num_problems": 2,
                    "wall_time_seconds": 10,
                    "problems": [{"problem_index": 0}],
                    "metrics": {"rollout_accuracy": 0.5},
                    "memory_sizes": {"failure_cases": 2},
                },
                {
                    "num_problems": 1,
                    "wall_time_seconds": 12,
                    "problems": [{"problem_index": 1}],
                    "metrics": {"rollout_accuracy": 1.0},
                    "memory_sizes": {"failure_cases": 1},
                },
            ]
        )
        self.assertEqual(merged["num_problems"], 3)
        self.assertAlmostEqual(merged["metrics"]["rollout_accuracy"], 2 / 3)
        self.assertEqual(merged["memory_sizes"]["failure_cases"], 3)
        self.assertEqual(merged["wall_time_seconds"], 12)

    def test_grpo_gradient_synchronization_averages_all_ranks(self):
        class FakeGradient:
            def __init__(self, value):
                self.value = value

            def div_(self, divisor):
                self.value /= divisor

        class FakeParameter:
            requires_grad = True
            device = SimpleNamespace(type="cpu")

            def __init__(self, value):
                self.grad = FakeGradient(value)

        class FakeModel:
            def __init__(self, parameters):
                self._parameters = parameters

            def parameters(self):
                return self._parameters

        class FakeReduceOp:
            SUM = "sum"

        class FakeDistributed:
            ReduceOp = FakeReduceOp

            def __init__(self):
                self.calls = []
                self.barrier_calls = []

            def monitored_barrier(self, *, group, timeout, wait_all_ranks):
                self.barrier_calls.append((group, timeout, wait_all_ranks))

            def all_reduce(self, gradient, *, op):
                self.calls.append((gradient, op))

        class FakeTorch:
            def __init__(self):
                self.distributed = FakeDistributed()

        trainer = object.__new__(GRPOTrainer)
        trainer.distributed = True
        trainer.distributed_rank = 0
        trainer.distributed_world_size = 6
        trainer.checkpoint_group = object()
        trainer.rank_ready_timeout = 30
        trainer.update_count = 0
        trainer.torch = FakeTorch()
        parameters = [FakeParameter(12.0), FakeParameter(6.0)]
        trainer.model = FakeModel(parameters)

        trainer._synchronize_gradients()

        self.assertEqual(
            trainer.torch.distributed.barrier_calls,
            [(trainer.checkpoint_group, timedelta(seconds=30), True)],
        )
        self.assertEqual([parameter.grad.value for parameter in parameters], [2.0, 1.0])
        self.assertEqual(
            [op for _, op in trainer.torch.distributed.calls],
            ["sum", "sum"],
        )


if __name__ == "__main__":
    unittest.main()
