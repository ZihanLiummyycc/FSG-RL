"""Evaluate a solver using only question text as input."""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
from pathlib import Path
import re
from typing import Any

from fsg_rl.datasets import read_jsonl, write_jsonl
from fsg_rl.evaluation_io import check_resume, evaluation_config, file_info, saved_rows, write_json
from fsg_rl.graph_evaluation import sample_evaluation_data
from fsg_rl.question_only import PROTOCOL, question_rollout, score_answer
from fsg_rl.rollout import TransformersPolicy
from fsg_rl.schemas import Problem


def evaluate_one(
    source: dict[str, Any], label: str, policy: TransformersPolicy, index: int,
) -> dict[str, Any]:
    problem = Problem(id=source["id"], text=source["text"], split="test")
    result = {"id": problem.id, "adapter": label, "protocol": PROTOCOL}
    try:
        rollout = question_rollout(policy, problem, index)
        scored = score_answer(rollout.raw_text, source["gold_answer"])
        result.update(
            status="completed", final_answer_correct=bool(scored["reward"]),
            answer_scoring=scored, rollout=rollout.to_dict(),
        )
    except Exception as exc:
        result.update(status="error", final_answer_correct=False, error=f"{type(exc).__name__}: {exc}")
    return result


def evaluate_adapter(args: argparse.Namespace, label: str, adapter: str) -> dict[str, Any]:
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", label):
        raise ValueError("Unsafe adapter label")
    records = sample_evaluation_data(read_jsonl(args.data), count=args.limit, seed=args.seed)
    for row in records:
        if not isinstance(row.get("text"), str) or not row["text"].strip():
            raise ValueError(f"Missing question text: {row['id']}")
        if row.get("gold_answer") is None or not str(row["gold_answer"]).strip():
            raise ValueError(f"Private gold_answer is required for scoring: {row['id']}")
    if importlib.util.find_spec("sympy") is None:
        raise RuntimeError("Install requirements.txt (including sympy) before scoring")
    config = evaluation_config(
        args.base_model, adapter, args.max_new_tokens, args.seed,
        base_revision=args.base_revision, adapter_revision=args.adapter_revision,
    )
    output = args.output_dir
    result_path = output / f"{label}_results.jsonl"
    settings = {
        "protocol": PROTOCOL, "config": config,
        "data": file_info(args.data), "count": len(records),
    }
    check_resume(output / f"{label}_settings.json", settings, [result_path], resume=args.resume)
    ids = [row["id"] for row in records]
    saved = saved_rows(result_path, ids, protocol=PROTOCOL, adapter=label, retry_errors=args.retry_errors)
    if len(saved) < len(ids):
        policy = TransformersPolicy(config, trainable=False)
        try:
            for index, row in enumerate(records):
                if row["id"] in saved:
                    continue
                saved[row["id"]] = evaluate_one(row, label, policy, index)
                write_jsonl(result_path, (saved[key] for key in ids if key in saved))
                print(f"{label} evaluated={len(saved)}/{len(ids)}", flush=True)
        finally:
            del policy
            gc.collect()
    summary = {
        "protocol": PROTOCOL, "records": len(saved),
        "final_answer_accuracy": sum(row["final_answer_correct"] for row in saved.values()) / len(saved),
        "errors": sum(row["status"] != "completed" for row in saved.values()),
    }
    write_json(output / f"{label}_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Private scoring JSONL")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--base-revision")
    parser.add_argument("--adapter", required=True, help="LABEL=PATH")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--adapter-revision")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=200, help="Number of questions to sample without replacement")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-errors", action="store_true")
    args = parser.parse_args()
    if args.retry_errors and not args.resume:
        parser.error("--retry-errors requires --resume")
    if "=" not in args.adapter:
        parser.error("--adapter must be LABEL=PATH")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    label, adapter = args.adapter.split("=", 1)
    summary = evaluate_adapter(args, label, adapter)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
