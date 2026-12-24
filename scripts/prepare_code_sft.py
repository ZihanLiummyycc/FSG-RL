#!/usr/bin/env python3
"""Create code-aware SFT records and a 50/25/25 replay mixture."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from fsg_rl.code_sft import build_code_sft_record, build_replay_mix
from fsg_rl.datasets import check_training_record, read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--private-train", required=True)
    parser.add_argument("--private-validation", required=True)
    parser.add_argument("--teacher-master", required=True)
    parser.add_argument("--graph-train", required=True)
    parser.add_argument("--solve-train", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--code-repeats", type=int, default=2)
    parser.add_argument("--replay-per-task", type=int)
    args = parser.parse_args()

    private_train = read_jsonl(Path(args.private_train))
    private_validation = read_jsonl(Path(args.private_validation))
    masters = {
        row["id"]: row for row in read_jsonl(Path(args.teacher_master))
    }
    missing = {
        row["id"] for row in private_train + private_validation
    } - set(masters)
    if missing:
        raise ValueError(f"Teacher masters missing IDs: {sorted(missing)[:10]}")

    for row in private_train:
        check_training_record(row)
        check_training_record(masters[row["id"]])
    code_train = [
        build_code_sft_record(row, masters[row["id"]])
        for row in private_train
    ]
    code_validation = [
        build_code_sft_record(row, masters[row["id"]])
        for row in private_validation
    ]
    graph_train = read_jsonl(Path(args.graph_train))
    solve_train = read_jsonl(Path(args.solve_train))
    replay_per_task = (
        len(code_train) if args.replay_per_task is None else args.replay_per_task
    )
    mixed_train = build_replay_mix(
        code_train,
        graph_train,
        solve_train,
        seed=args.seed,
        code_repeats=args.code_repeats,
        replay_per_task=replay_per_task,
    )

    train_ids = set()
    task_counts: Dict[str, int] = {}
    for record in mixed_train:
        check_training_record(record)
        source_id = (
            record.get("metadata", {}).get("source_problem_id")
            or record.get("source_problem_id")
            or str(record["id"]).split(":", 1)[0]
        )
        train_ids.add(str(source_id))
        task = str(record.get("task", "unknown"))
        task_counts[task] = task_counts.get(task, 0) + 1
    validation_ids = {row["metadata"]["source_problem_id"] for row in code_validation}
    overlap = train_ids & validation_ids
    if overlap:
        raise ValueError(f"SFT training and validation overlap on {sorted(overlap)[:10]}")

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "code_train": output_dir / "code_sft_train_158.jsonl",
        "code_validation": output_dir / "code_sft_validation_17.jsonl",
        "mixed_train": output_dir / "code_sft_mixed_train.jsonl",
    }
    write_jsonl(paths["code_train"], code_train)
    write_jsonl(paths["code_validation"], code_validation)
    write_jsonl(paths["mixed_train"], mixed_train)

    manifest = {
        "code_train_rows": len(code_train),
        "code_validation_rows": len(code_validation),
        "mixed_train_rows": len(mixed_train),
        "mixed_task_counts": task_counts,
        "code_train_validation_overlap": len(overlap),
        "code_repeats": args.code_repeats,
        "replay_per_task": replay_per_task,
        "seed": args.seed,
        "self_contained_code_prompt_rows": sum(
            _has_self_contained_prompt(record)
            for record in mixed_train
            if record.get("task") == "solve_with_executable_function_graph"
        ),
        "outputs": {key: str(value) for key, value in paths.items()},
        "privacy": (
            "Prompts contain only problem and public graph. Hidden tests, target_call, "
            "mutants, and private verifier implementations are excluded."
        ),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def _has_self_contained_prompt(record: Dict[str, Any]) -> bool:
    messages = record.get("messages", [])
    if not messages:
        return False
    content = messages[0].get("content", "")
    if isinstance(content, list):
        content = " ".join(
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict)
        )
    normalized = " ".join(str(content).split())
    return "executed alone in a fresh Python 3 interpreter" in normalized


if __name__ == "__main__":
    main()
