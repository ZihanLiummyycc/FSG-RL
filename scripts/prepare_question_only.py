from __future__ import annotations

import argparse
import json
from pathlib import Path

from fsg_rl.evaluation_provenance import sha256
from main import load_config


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare a new question-only training run from an existing config; this does not reconstruct historical training."
    )
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config-out", type=Path, required=True)
    args = parser.parse_args()
    data = args.data.expanduser().resolve()
    if not data.is_file():
        parser.error(f"Training data does not exist: {data}")
    if not args.adapter.strip():
        parser.error("--adapter must be nonempty")
    config = load_config(args.base_config.expanduser().resolve())
    config["experiment"] = {"input_protocol": "question_only_v1", "data_sha256": sha256(data)}
    config.setdefault("dataset", {})["algorithm_problem_dataset_path"] = str(data)
    adapter_path = Path(args.adapter).expanduser()
    adapter = str(adapter_path.resolve()) if adapter_path.exists() else args.adapter
    policy = config.setdefault("policy", {})
    policy.update(backend="transformers", adapter_name_or_path=adapter,
                  reference_adapter_name_or_path=adapter)
    policy.pop("adapter_revision", None)
    policy.pop("reference_adapter_revision", None)
    config["teacher"] = {"enabled": False}
    config["repair"] = {"enabled": False}
    config.setdefault("decomposition", {})["backend"] = "dataset"
    config.setdefault("grpo", {})["advantage_mode"] = "sequence"
    output = args.output_dir.expanduser().resolve()
    training = config.setdefault("training", {})
    training.update(output_dir=str(output), lora_dropout=0.0)
    training.pop("initial_update_count", None)
    training.pop("resume_optimizer_path", None)
    config["output"] = {
        "summary_path": str(output / "summary.json"),
        "trajectory_path": str(output / "trajectories.jsonl"),
        "include_problem_records_in_summary": False,
    }
    config.pop("memory", None)
    destination = args.config_out.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(config, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(destination)


if __name__ == "__main__":
    main()
