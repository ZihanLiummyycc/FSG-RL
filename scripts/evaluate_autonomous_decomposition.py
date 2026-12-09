


from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

from fsg_rl.graph_evaluation import (
    annotated_graph, audit_graph, evaluation_report, generate_graph, problem_text,
    review_sample, sample_evaluation_data, solve_with_graph, summarize_reviews,
)
from fsg_rl.rollout import TransformersPolicy
from fsg_rl.evaluation_provenance import artifact_identity, code_hashes, pinned_policy, sha256


def read_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"Expected JSON objects: {path}")
    return rows


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    temporary.replace(path)


def questions_hash(rows: list[dict[str, Any]]) -> str:
    questions = [{"id": str(row["id"]), "text": problem_text(row)} for row in rows]
    return hashlib.sha256(json.dumps(questions, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def open_stage(output: Path, name: str, manifest: dict[str, Any], *, resume: bool) -> None:
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{name}_manifest.json"
    if path.exists():
        if not resume:
            raise FileExistsError(f"Stage already exists: {path}; use --resume with identical settings")
        if json.loads(path.read_text()) != manifest:
            raise ValueError(f"Cannot resume {name}: input/model/config/code provenance differs")
    else:
        if list(output.glob(f"{name}_results*.jsonl")):
            raise ValueError("Results without a matching provenance manifest cannot be resumed")
        write_json(path, manifest)


def saved_rows(path: Path, ids: list[str], *, resume: bool) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    if not resume:
        raise FileExistsError(path)
    rows = read_rows(path)
    result = {row["id"]: row for row in rows}
    if len(result) != len(rows) or not set(result).issubset(ids):
        raise ValueError(f"Saved result IDs do not match evaluation data: {path}")
    return result


def model_config(args: argparse.Namespace, adapter: str, tokens: int) -> dict[str, Any]:
    return {
        "policy": {"backend": "transformers", "model_name_or_path": args.base_model,
                   "adapter_name_or_path": adapter, "dtype": "bfloat16", "device_map": "auto",
                   "quantization": "4bit", "trust_remote_code": False},
        "rollout": {"max_new_tokens": tokens, "temperature": 0.0, "top_p": 0.95,
                    "do_sample": False, "enable_thinking": False,
                    "repetition_penalty": 1.0, "seed": args.seed},
    }


def release_memory() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def run_generation(args: argparse.Namespace, data: list[dict[str, Any]]) -> None:
    config = model_config(args, args.graph_adapter, args.graph_max_new_tokens)
    base = artifact_identity(args.base_model, args.base_revision)
    adapter = artifact_identity(args.graph_adapter, args.graph_revision)
    config["policy"] = pinned_policy(config["policy"], base, adapter)
    manifest = {
        "question_inputs_sha256": questions_hash(data), "records": len(data),
        "config": config, "max_nodes": args.max_nodes, "graph_attempts_per_problem": 1,
        "adapter": adapter, "base_model": base,
        "code_sha256": code_hashes(Path(__file__)),
        "prompt": "graph-SFT system prompt; question/id only; fixed max_nodes; empty memory; no labels or reference graphs",
    }
    output = args.output_dir
    open_stage(output, "graph", manifest, resume=args.resume)
    ids = [row["id"] for row in data]
    result_path = output / "graph_results.jsonl"
    saved = saved_rows(result_path, ids, resume=args.resume)
    if len(saved) != len(data):
        policy = TransformersPolicy(config, trainable=False)
        try:
            for index, row in enumerate(data):
                if row["id"] in saved:
                    continue
                saved[row["id"]] = generate_graph(row, policy, max_nodes=args.max_nodes,
                    max_new_tokens=args.graph_max_new_tokens, index=index)
                write_rows(result_path, [saved[key] for key in ids if key in saved])
                print(f"graphs={len(saved)}/{len(data)} id={row['id']} status={saved[row['id']]['status']}", flush=True)
        finally:
            del policy
            release_memory()
    graphs = [saved[key] for key in ids]
    write_json(output / "graph_quality_summary.json", evaluation_report(graphs))
    review_path = output / "semantic_review_template.jsonl"
    if not review_path.exists():
        write_rows(review_path, review_sample(data, graphs, count=args.review_sample_size, seed=args.seed))


def run_solving(args: argparse.Namespace, data: list[dict[str, Any]]) -> None:
    graph_dir = args.graphs_dir or args.output_dir
    graph_path = graph_dir / "graph_results.jsonl"
    graph_manifest = json.loads((graph_dir / "graph_manifest.json").read_text())
    if graph_manifest["question_inputs_sha256"] != questions_hash(data):
        raise ValueError("Frozen graphs and scoring data differ in question text, IDs, or order")
    graphs = read_rows(graph_path)
    ids = [row["id"] for row in data]
    if [row["id"] for row in graphs] != ids:
        raise ValueError("Frozen graphs must contain exactly one attempt for every question, in data order")
    graph_by_id = {row["id"]: row for row in graphs}
    for row in data:
        if row.get("gold_answer") is None or not str(row["gold_answer"]).strip():
            raise ValueError("Scoring requires the private gold_answer field; public HF eval inputs alone are insufficient")
        annotation = audit_graph(annotated_graph(row), problem_id=row["id"], max_nodes=64)
        if not annotation["valid_graph"]:
            raise ValueError(f"Invalid annotated comparison graph for {row['id']}: {annotation['errors']}")
        saved = graph_by_id[row["id"]]
        quality = audit_graph(saved["graph"], problem_id=row["id"], max_nodes=graph_manifest["max_nodes"])
        if saved["quality"] != quality:
            raise ValueError(f"Frozen graph audit differs from current evaluation code: {row['id']}")
    config = model_config(args, args.solver_adapter, args.solver_max_new_tokens)
    base = artifact_identity(args.base_model, args.base_revision)
    adapter = artifact_identity(args.solver_adapter, args.solver_revision)
    config["policy"] = pinned_policy(config["policy"], base, adapter)
    manifest = {
        "data_sha256": sha256(args.data), "question_inputs_sha256": questions_hash(data),
        "graph_results_sha256": sha256(graph_path), "graph_manifest_sha256": sha256(graph_dir / "graph_manifest.json"),
        "config": config, "solver_adapter": adapter,
        "base_model": base, "code_sha256": code_hashes(Path(__file__)),
        "conditions": ["annotated", "generated"],
        "scoring": "Same main-span answer extraction/equivalence; no graph-specific private tests or self-tests",
        "budget": "Equal solver token cap; graph-generation cost reported separately; not an equal-total-compute comparison",
    }
    output = args.output_dir
    open_stage(output, "solve", manifest, resume=args.resume)
    saved = {condition: saved_rows(output / f"solve_results_{condition}.jsonl", ids, resume=args.resume)
             for condition in ("annotated", "generated")}
    for condition, rows in saved.items():
        if any(row.get("condition") != condition for row in rows.values()):
            raise ValueError(f"Saved results do not match condition {condition!r}")
    if any(len(rows) != len(data) for rows in saved.values()):
        policy = TransformersPolicy(config, trainable=False)
        try:
            for index, row in enumerate(data):
                for condition in ("annotated", "generated"):
                    if row["id"] in saved[condition]:
                        continue
                    generated = graph_by_id[row["id"]]
                    graph = annotated_graph(row) if condition == "annotated" else generated["graph"]
                    valid = condition == "annotated" or generated["quality"]["valid_graph"]
                    result = solve_with_graph(row, graph, policy, condition=condition,
                                              index=index, graph_valid=valid)
                    saved[condition][row["id"]] = result
                    write_rows(output / f"solve_results_{condition}.jsonl", [saved[condition][key] for key in ids if key in saved[condition]])
                    print(f"condition={condition} rows={len(saved[condition])}/{len(data)} id={row['id']} correct={result['final_answer_correct']}", flush=True)
        finally:
            del policy
            release_memory()
    report = evaluation_report(graphs, [saved["annotated"][key] for key in ids],
                                [saved["generated"][key] for key in ids])
    write_json(output / "downstream_summary.json", report)
    print(json.dumps(report, indent=2))


def validate_scoring_data(data: list[dict[str, Any]]) -> None:
    for row in data:
        if row.get("gold_answer") is None or not str(row["gold_answer"]).strip():
            raise ValueError("Downstream evaluation requires private gold_answer fields, not just public HF inputs")
        quality = audit_graph(annotated_graph(row), problem_id=row["id"], max_nodes=64)
        if not quality["valid_graph"]:
            raise ValueError(f"Invalid annotated comparison graph for {row['id']}: {quality['errors']}")
    if importlib.util.find_spec("sympy") is None:
        raise RuntimeError("Install requirements.txt (including sympy) before scoring mathematical equivalence")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["generate", "solve", "all", "review"], default="all")
    parser.add_argument("--data", type=Path, help="Evaluation JSONL to sample without replacement")
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-9B-Base")
    parser.add_argument("--base-revision", help="Fixed Hub commit; not needed for a local model directory")
    parser.add_argument("--graph-adapter", help="Checkpoint whose autonomous decomposition ability is evaluated")
    parser.add_argument("--graph-revision", help="Fixed Hub commit; not needed for a local graph adapter")
    parser.add_argument("--solver-adapter", help="Same solver for annotated and generated graphs")
    parser.add_argument("--solver-revision", help="Fixed Hub commit; not needed for a local solver adapter")
    parser.add_argument("--graphs-dir", type=Path, help="Previously frozen generation output, for --stage solve")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-nodes", type=int, default=8)
    parser.add_argument("--graph-max-new-tokens", type=int, default=4096)
    parser.add_argument("--solver-max-new-tokens", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42, help="Seed for evaluation sampling and generation")
    parser.add_argument("--limit", type=int, default=150,
                        help="Number of questions to sample without replacement (default: 150)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--review-sample-size", type=int, default=80)
    parser.add_argument("--reviews", type=Path, help="Completed review JSONL for --stage review")
    args = parser.parse_args()
    if args.stage == "review":
        if not args.reviews:
            parser.error("--reviews is required for review aggregation")
        report = summarize_reviews(read_rows(args.reviews))
        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_json(args.output_dir / "semantic_review_summary.json", report)
        print(json.dumps(report, indent=2))
        return
    if not args.data:
        parser.error("--data is required")
    if args.stage in {"all", "solve"} and not args.solver_adapter:
        parser.error("--solver-adapter is required for downstream evaluation")
    if not args.graph_adapter:
        args.graph_adapter = args.solver_adapter
        args.graph_revision = args.graph_revision or args.solver_revision
    if args.stage in {"all", "generate"} and not args.graph_adapter:
        parser.error("--graph-adapter is required for graph generation")
    if args.graphs_dir and args.stage != "solve":
        parser.error("--graphs-dir is only supported with --stage solve")
    if min(args.max_nodes, args.graph_max_new_tokens, args.solver_max_new_tokens) < 1:
        parser.error("Node and token budgets must be positive")
    if args.limit < 1 or args.review_sample_size < 0:
        parser.error("limit must be positive and review-sample-size non-negative")
    data = read_rows(args.data)
    try:
        data = sample_evaluation_data(data, count=args.limit, seed=args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    for row in data:
        problem_text(row)
    if args.stage in {"solve", "all"}:
        validate_scoring_data(data)
    if args.stage in {"generate", "all"}:
        run_generation(args, data)
    if args.stage in {"solve", "all"}:
        run_solving(args, data)


if __name__ == "__main__":
    main()
