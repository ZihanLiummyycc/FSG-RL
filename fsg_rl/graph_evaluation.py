





from __future__ import annotations

import ast
from collections import defaultdict, deque
import json
import math
import random
import re
from typing import Any, Mapping, Sequence

from .answer_equivalence import check_answer_equivalence
from .api_client import extract_json_object
from .executable_eval import check_exact_tags, check_python_signatures
from .parsing import parse_tagged_function_spans, span_by_node
from .schemas import FunctionGraph, MemoryContext, Problem
from .sft_data import _GRAPH_SFT_SYSTEM_PROMPT


OUTPUT_TYPES = {"formula", "values", "python_function", "proof_claim", "final_answer"}
RELATIONS = {"uses_value", "implements_formula", "aggregates_result", "equivalent_output"}
QUALITY_FLAGS = (
    "json_object", "schema_valid", "ids_valid", "edges_valid", "acyclic",
    "main_is_sink", "all_nodes_reach_main", "signatures_valid", "within_node_limit",
    "valid_graph", "nontrivial_decomposition", "nontrivial_valid_graph",
)


def problem_text(row: Mapping[str, Any]) -> str:
    text = row.get("text", row.get("problem", row.get("question")))
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Missing question for {row.get('id')!r}")
    return text.strip()


def sample_evaluation_data(data: Sequence[dict[str, Any]], *, count: int = 150,
                           seed: int = 42) -> list[dict[str, Any]]:
    if count < 1:
        raise ValueError("Evaluation sample size must be positive")
    ids = [row.get("id") for row in data]
    if not data or any(not isinstance(key, str) or not key for key in ids) or len(set(ids)) != len(ids):
        raise ValueError("Evaluation data needs non-empty, unique string IDs")
    if len(data) < count:
        raise ValueError(f"Requested {count} evaluation questions, but data contains only {len(data)}")
    return random.Random(seed).sample(list(data), count)


def source_name(row: Mapping[str, Any]) -> str:
    return str(row.get("source") or row.get("metadata", {}).get("source") or "unknown")


def graph_messages(row: Mapping[str, Any], max_nodes: int) -> list[dict[str, Any]]:

    return [
        {"role": "system", "content": [{"type": "text", "text": _GRAPH_SFT_SYSTEM_PROMPT}]},
        {"role": "user", "content": [{"type": "text", "text": json.dumps({
            "problem_id": str(row["id"]), "problem": problem_text(row),
            "memory": [], "max_nodes": max_nodes,
        }, ensure_ascii=False)}]},
    ]


def audit_graph(data: Any, *, problem_id: str, max_nodes: int) -> dict[str, Any]:



    result: dict[str, Any] = {key: False for key in QUALITY_FLAGS}
    result.update(node_count=0, edge_count=0, executable_node_count=0, errors=[],
                  output_type_contract="sft_nonempty_string_v1")
    result["json_object"] = isinstance(data, dict)
    if not isinstance(data, dict):
        result["errors"].append("Graph must be an object")
        return result
    nodes, edges = data.get("nodes"), data.get("edges")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        result["errors"].append("nodes and edges must be arrays")
        return result
    result.update(node_count=len(nodes), edge_count=len(edges),
                  within_node_limit=0 < len(nodes) <= max_nodes,
                  nontrivial_decomposition=len(nodes) > 1)
    required = ("id", "name", "question", "signature", "expected_output_type")
    schema_valid = bool(nodes) and all(
        isinstance(node, dict)
        and all(isinstance(node.get(key), str) and node[key].strip() for key in required)
        and isinstance(node.get("verification_spec"), dict)
        for node in nodes
    ) and data.get("problem_id") == problem_id
    result["schema_valid"] = bool(schema_valid)
    result["canonical_verifier_types_only"] = bool(schema_valid) and all(
        node["expected_output_type"] in OUTPUT_TYPES for node in nodes
    )
    if not schema_valid:
        result["errors"].append("Missing/invalid node fields, output type, or problem_id")
        return result
    ids = [node["id"] for node in nodes]
    result["ids_valid"] = len(set(ids)) == len(ids) and "main" in ids and all(
        re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", value) is not None for value in ids
    )
    result["executable_node_count"] = sum(node["expected_output_type"] == "python_function" for node in nodes)
    signatures_valid = True
    for node in nodes:
        if node["expected_output_type"] != "python_function":
            continue
        try:
            tree = ast.parse(f"def {node['signature']}:\n    pass\n")
            compile(tree, "<graph-signature>", "exec")
            valid = len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef)
            if valid:
                function = tree.body[0]
                valid = len(function.body) == 1 and isinstance(function.body[0], ast.Pass)
            if not valid:
                raise ValueError("Not a single function signature")
        except (SyntaxError, ValueError, TypeError):
            signatures_valid = False
            result["errors"].append(f"Invalid signature: {node['id']}")
    result["signatures_valid"] = signatures_valid
    edge_keys = []
    for edge in edges:
        if not isinstance(edge, dict) or not all(isinstance(edge.get(k), str) for k in ("source", "target", "relation_type")):
            break
        if edge["source"] not in ids or edge["target"] not in ids or edge["source"] == edge["target"] or edge["relation_type"] not in RELATIONS:
            break
        if not isinstance(edge.get("check_method", ""), (str, dict)):
            break
        edge_keys.append((edge["source"], edge["target"]))
    result["edges_valid"] = len(edge_keys) == len(edges) and len(set(edge_keys)) == len(edge_keys)
    if result["ids_valid"] and result["edges_valid"]:
        successors = {key: set() for key in ids}
        parents = {key: set() for key in ids}
        for source, target in edge_keys:
            successors[source].add(target)
            parents[target].add(source)
        indegree = {key: len(value) for key, value in parents.items()}
        queue = deque(key for key in ids if indegree[key] == 0)
        visited = []
        while queue:
            key = queue.popleft()
            visited.append(key)
            for child in successors[key]:
                indegree[child] -= 1
                if indegree[child] == 0:
                    queue.append(child)
        result["acyclic"] = len(visited) == len(ids)
        result["main_is_sink"] = not successors["main"]
        ancestors, stack = set(), ["main"]
        while stack:
            key = stack.pop()
            if key not in ancestors:
                ancestors.add(key)
                stack.extend(parents[key])
        result["all_nodes_reach_main"] = len(ancestors) == len(ids)
        positions = {key: index for index, key in enumerate(ids)}
        result["listed_in_topological_order"] = all(positions[s] < positions[t] for s, t in edge_keys)
    required_flags = QUALITY_FLAGS[:9]
    result["valid_graph"] = all(result[key] for key in required_flags)
    result["nontrivial_valid_graph"] = result["valid_graph"] and result["nontrivial_decomposition"]
    result["errors"].extend(key for key in required_flags if not result[key])
    return result


def public_graph(data: dict[str, Any]) -> FunctionGraph:

    graph = FunctionGraph.from_dict(data)
    for node in graph.nodes:
        spec = node.verification_spec
        node.verification_spec = {
            key: value for key in ("check_types", "semantic_requirements")
            if isinstance((value := spec.get(key)), list)
            and all(isinstance(item, str) for item in value)
        }
    return graph


def annotated_graph(row: Mapping[str, Any]) -> dict[str, Any]:
    data = row.get("function_graph", row.get("metadata", {}).get("function_graph"))
    if not isinstance(data, dict):
        raise ValueError(f"Missing annotated public graph: {row.get('id')}")
    return data


def generate_graph(row: Mapping[str, Any], policy: Any, *, max_nodes: int,
                   max_new_tokens: int, index: int) -> dict[str, Any]:
    result: dict[str, Any] = {
        "id": str(row["id"]), "source": source_name(row), "raw_text": "",
        "graph": None, "status": "invalid_graph", "generation_seconds": 0.0,
        "prompt_token_count": 0, "completion_token_count": 0,
    }
    try:
        generation = policy.generate_messages(graph_messages(row, max_nodes), temperature=0.0,
            top_p=0.95, max_new_tokens=max_new_tokens, seed_offset=index)
    except Exception as exc:


        raise RuntimeError(f"Graph generation failed for {row['id']}") from exc
    result.update(raw_text=generation.text, generation_seconds=generation.generation_seconds,
                  prompt_token_count=len(generation.prompt_token_ids),
                  completion_token_count=len(generation.completion_token_ids))
    try:
        payload = extract_json_object(generation.text)
        data = payload.get("function_graph", payload)
        result["graph"] = data
    except (ValueError, TypeError, KeyError) as exc:
        result["parse_error"] = str(exc)
    result["quality"] = audit_graph(result["graph"], problem_id=result["id"], max_nodes=max_nodes)
    if result["quality"]["valid_graph"]:
        result["status"] = "completed"
    return result


def solve_with_graph(row: Mapping[str, Any], graph_data: dict[str, Any] | None,
                     policy: Any, *, condition: str, index: int,
                     graph_valid: bool) -> dict[str, Any]:
    result = {
        "id": str(row["id"]), "source": source_name(row), "condition": condition,
        "status": "invalid_graph", "graph_valid": graph_valid,
        "final_answer_correct": False, "generated_answer": None,
        "tags_exact": False, "signature_exact": False, "python_syntax_valid": False,
        "executable_node_count": 0,
        "generation_seconds": 0.0, "prompt_token_count": 0, "completion_token_count": 0,
    }
    gold = row.get("gold_answer")
    if gold is None or not str(gold).strip():
        raise ValueError(f"Downstream scoring requires gold_answer for {row['id']}")
    if not graph_valid or graph_data is None:
        return result
    graph = public_graph(graph_data)

    problem = Problem(id=str(row["id"]), text=problem_text(row))
    rollout = policy.rollout(problem, graph, MemoryContext(), rollout_index=index)
    spans = parse_tagged_function_spans(rollout.raw_text, graph)
    main = span_by_node(spans, "main")
    predicted = main.extracted_answer if main else None
    correct = predicted is not None and check_answer_equivalence(predicted, str(gold)).equivalent
    signatures = check_python_signatures(spans, graph)
    executable_ids = set(signatures["nodes"])
    syntax_valid = bool(executable_ids)
    spans_by_id = {span.node_id: span for span in spans}
    for node_id in executable_ids:
        span = spans_by_id.get(node_id)
        if span is None or len(span.code_blocks) != 1:
            syntax_valid = False
        else:
            try:
                ast.parse(span.code_blocks[0])
            except SyntaxError:
                syntax_valid = False
    result.update(status="completed", generated_text=rollout.raw_text,
                  generated_answer=predicted, final_answer_correct=bool(correct),
                  tags_exact=bool(check_exact_tags(rollout.raw_text, graph)["passed"]),
                  signature_exact=bool(signatures["passed"]), python_syntax_valid=syntax_valid,
                  executable_node_count=len(executable_ids),
                  generation_seconds=rollout.generation_seconds,
                  prompt_token_count=len(rollout.prompt_token_ids),
                  completion_token_count=len(rollout.completion_token_ids))
    return result


def quality_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    result = {"records": n}
    result.update({key + "_rate": sum(bool(row["quality"].get(key)) for row in rows) / n if n else 0.0
                   for key in QUALITY_FLAGS})
    result["mean_node_count"] = sum(row["quality"]["node_count"] for row in rows) / n if n else 0.0
    return result


def _accuracy(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    valid = [row for row in rows if row["graph_valid"]]
    return {
        "records": n,
        "correct": sum(bool(row["final_answer_correct"]) for row in rows),
        "accuracy": sum(bool(row["final_answer_correct"]) for row in rows) / n if n else 0.0,
        "valid_graph_records": len(valid),
        "accuracy_given_valid_graph": sum(bool(row["final_answer_correct"]) for row in valid) / len(valid) if valid else None,
        "mean_solver_completion_tokens": sum(row.get("completion_token_count", 0) for row in rows) / n if n else 0.0,
    }


def paired_downstream(annotated: Sequence[Mapping[str, Any]], generated: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    left = {row["id"]: row for row in annotated}
    right = {row["id"]: row for row in generated}
    if len(left) != len(annotated) or len(right) != len(generated) or set(left) != set(right):
        raise ValueError("Paired conditions must have identical, unique IDs")
    improved = sum(not left[key]["final_answer_correct"] and right[key]["final_answer_correct"] for key in left)
    regressed = sum(left[key]["final_answer_correct"] and not right[key]["final_answer_correct"] for key in left)
    discordant = improved + regressed
    p = min(1.0, 2 * sum(math.comb(discordant, i) for i in range(min(improved, regressed) + 1)) / 2**discordant) if discordant else 1.0
    a, g = _accuracy(annotated), _accuracy(generated)
    return {"annotated": a, "generated": g, "accuracy_delta": g["accuracy"] - a["accuracy"],
            "improved": improved, "regressed": regressed, "mcnemar_exact_p": p}


def evaluation_report(graphs: Sequence[Mapping[str, Any]], annotated: Sequence[Mapping[str, Any]] = (),
                      generated: Sequence[Mapping[str, Any]] = ()) -> dict[str, Any]:
    graph_ids = [row["id"] for row in graphs]
    if len(set(graph_ids)) != len(graph_ids):
        raise ValueError("Duplicate graph IDs")
    groups: dict[str, list[Any]] = defaultdict(list)
    for row in graphs:
        groups[row["source"]].append(row)
    report: dict[str, Any] = {
        "graph_quality": quality_summary(graphs),
        "graph_quality_by_source": {source: quality_summary(rows) for source, rows in sorted(groups.items())},
        "scope": "Structural metrics are not mathematical correctness. Generated tests are not scored. Invalid graphs count as downstream failures. No Full success comparison is defined across different interfaces.",
    }
    if annotated or generated:
        if set(graph_ids) != {row["id"] for row in generated}:
            raise ValueError("Downstream results must include every generated graph attempt")
        report["downstream"] = paired_downstream(annotated, generated)
        report["downstream_by_source"] = {
            source: paired_downstream([row for row in annotated if row["source"] == source],
                                     [row for row in generated if row["source"] == source])
            for source in sorted(groups)
        }
        n = len(graphs)
        report["mean_graph_generation_tokens"] = sum(row.get("completion_token_count", 0) for row in graphs) / n if n else 0.0
        report["mean_autonomous_total_completion_tokens"] = report["mean_graph_generation_tokens"] + report["downstream"]["generated"]["mean_solver_completion_tokens"]
    return report


def review_sample(data: Sequence[Mapping[str, Any]], graphs: Sequence[Mapping[str, Any]],
                  *, count: int, seed: int) -> list[dict[str, Any]]:
    if count < 0:
        raise ValueError("Review sample count must be non-negative")
    by_id = {row["id"]: row for row in data}

    chosen = random.Random(seed).sample(list(graphs), min(count, len(graphs)))
    return [{
        "id": row["id"], "source": row["source"], "question": problem_text(by_id[row["id"]]),
        "generated_graph": row["graph"], "raw_graph_response": row["raw_text"],
        "reviewer": "", "mathematical_correctness": None,
        "decomposition_sufficiency": None, "dependency_correctness": None, "notes": "",
    } for row in chosen]


def summarize_reviews(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    fields = ("mathematical_correctness", "decomposition_sufficiency", "dependency_correctness")
    keys = [(row.get("id"), row.get("reviewer")) for row in rows]
    if len(set(keys)) != len(keys) or any(not key[0] or not key[1] for key in keys):
        raise ValueError("Each (id, reviewer) must be unique and non-empty")
    for row in rows:
        if any(type(row.get(field)) is not int or row[field] not in {0, 1, 2} for field in fields):
            raise ValueError("Complete every semantic rating with 0, 1, or 2")
    return {"reviews": len(rows), "unique_problems": len({row["id"] for row in rows}),
            "mean_ratings": {field: sum(row[field] for row in rows) / len(rows) if rows else None for field in fields},
            "fully_correct_review_rate": sum(all(row[field] == 2 for field in fields) for row in rows) / len(rows) if rows else None}
