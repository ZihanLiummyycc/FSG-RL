"""Evaluate graph generation and compare solving with generated and annotated graphs."""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
from pathlib import Path
from typing import Any

from fsg_rl.datasets import read_jsonl, write_jsonl
from fsg_rl.evaluation_io import check_resume, evaluation_config, file_info, saved_rows, write_json
from fsg_rl.graph_evaluation import (
    annotated_graph, audit_graph, evaluation_report, generate_graph, problem_text,
    review_sample, sample_evaluation_data, solve_with_graph, summarize_reviews,
)
from fsg_rl.rollout import TransformersPolicy


def release_memory() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def run_generation(args: argparse.Namespace, data: list[dict[str, Any]]) -> None:
    config = evaluation_config(
        args.base_model, args.graph_adapter, args.graph_max_new_tokens, args.seed,
        base_revision=args.base_revision, adapter_revision=args.graph_revision,
    )
    output = args.output_dir
    result_path = output / "graph_results.jsonl"
    settings = {
        "config": config, "max_nodes": args.max_nodes,
        "data": file_info(args.data), "count": len(data),
    }
    check_resume(output / "graph_settings.json", settings, [result_path], resume=args.resume)
    ids = [row["id"] for row in data]
    saved = saved_rows(result_path, ids)
    for row in data:
        if row["id"] in saved and saved[row["id"]].get("text") != problem_text(row):
            raise ValueError(f"Question text changed: {row['id']}")
    if len(saved) != len(data):
        policy = TransformersPolicy(config, trainable=False)
        try:
            for index, row in enumerate(data):
                if row["id"] in saved:
                    continue
                result = generate_graph(
                    row, policy, max_nodes=args.max_nodes,
                    max_new_tokens=args.graph_max_new_tokens, index=index,
                )
                result["text"] = problem_text(row)
                saved[row["id"]] = result
                write_jsonl(result_path, (saved[key] for key in ids if key in saved))
                print(f"graphs={len(saved)}/{len(data)} id={row['id']} status={result['status']}", flush=True)
        finally:
            del policy
            release_memory()
    graphs = [saved[key] for key in ids]
    write_json(output / "graph_quality_summary.json", evaluation_report(graphs))
    review_path = output / "semantic_review_template.jsonl"
    if not review_path.exists():
        write_jsonl(review_path, review_sample(data, graphs, count=args.review_sample_size, seed=args.seed))


def run_solving(args: argparse.Namespace, data: list[dict[str, Any]]) -> None:
    graph_dir = args.graphs_dir or args.output_dir
    graph_path = graph_dir / "graph_results.jsonl"
    graph_settings = json.loads((graph_dir / "graph_settings.json").read_text(encoding="utf-8"))
    graphs = read_jsonl(graph_path)
    if len(graphs) != len(data):
        raise ValueError("Expected one generated graph per question")
    for row, graph in zip(data, graphs):
        if graph.get("id") != row["id"] or graph.get("text") != problem_text(row):
            raise ValueError("Generated graphs and scoring data differ in question text, IDs, or order")
        quality = audit_graph(graph["graph"], problem_id=row["id"], max_nodes=graph_settings["max_nodes"])
        if graph["quality"] != quality:
            raise ValueError(f"Graph audit changed: {row['id']}")

    config = evaluation_config(
        args.base_model, args.solver_adapter, args.solver_max_new_tokens, args.seed,
        base_revision=args.base_revision, adapter_revision=args.solver_revision,
    )
    output = args.output_dir
    settings = {"config": config, "data": file_info(args.data), "graphs": file_info(graph_path)}
    paths = {name: output / f"solve_results_{name}.jsonl" for name in ("annotated", "generated")}
    check_resume(output / "solve_settings.json", settings, paths.values(), resume=args.resume)
    ids = [row["id"] for row in data]
    saved = {name: saved_rows(path, ids, condition=name) for name, path in paths.items()}
    if any(len(rows) != len(data) for rows in saved.values()):
        policy = TransformersPolicy(config, trainable=False)
        try:
            for index, row in enumerate(data):
                for condition, path in paths.items():
                    if row["id"] in saved[condition]:
                        continue
                    generated = graphs[index]
                    graph = annotated_graph(row) if condition == "annotated" else generated["graph"]
                    valid = condition == "annotated" or generated["quality"]["valid_graph"]
                    result = solve_with_graph(row, graph, policy, condition=condition,
                                              index=index, graph_valid=valid)
                    saved[condition][row["id"]] = result
                    rows = saved[condition]
                    write_jsonl(path, (rows[key] for key in ids if key in rows))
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
    parser.add_argument("--base-revision", help="Optional base model revision")
    parser.add_argument("--graph-adapter", help="Checkpoint whose autonomous decomposition ability is evaluated")
    parser.add_argument("--graph-revision", help="Optional graph adapter revision")
    parser.add_argument("--solver-adapter", help="Same solver for annotated and generated graphs")
    parser.add_argument("--solver-revision", help="Optional solver adapter revision")
    parser.add_argument("--graphs-dir", type=Path, help="Existing generation output for --stage solve")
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
        report = summarize_reviews(read_jsonl(args.reviews))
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
    data = read_jsonl(args.data)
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
