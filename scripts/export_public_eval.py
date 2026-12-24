#!/usr/bin/env python3
"""Export only evaluation prompt fields from a locked FSG-RL JSONL file."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


EXPECTED_ROWS = 400
FORBIDDEN_GRAPH_KEYS = {
    "gold_answer", "answer", "target_call", "tests", "expected",
    "expected_value", "expected_values", "formula", "values",
    "reference_code", "mutant_code", "reference_solution", "tagged_solution",
    "verifier_implementations",
    "reference_implementation", "mutant_implementation", "hidden_tests",
    "verification_graph", "verifier_annotation", "verifier_execution_audit",
}


def check_public_graph(value: object) -> None:
    if isinstance(value, dict):
        forbidden = FORBIDDEN_GRAPH_KEYS.intersection(value)
        if forbidden:
            raise ValueError(f"Private graph keys detected: {sorted(forbidden)}")
        for child in value.values():
            check_public_graph(child)
    elif isinstance(value, list):
        for child in value:
            check_public_graph(child)


def public_row(row: dict) -> dict:
    metadata = row.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError("Missing metadata")
    graph = metadata.get("function_graph")
    if not isinstance(graph, dict):
        raise ValueError("Missing public function_graph")
    check_public_graph(graph)
    problem_id = row.get("id")
    text = row.get("text")
    if not all(isinstance(value, str) and value.strip() for value in (problem_id, text)):
        raise ValueError("Missing problem ID or text")
    if any(isinstance(row.get(key), (dict, list)) for key in ("source", "difficulty")):
        raise ValueError("Expected scalar source and difficulty")
    if row.get("split") != "locked_test" or metadata.get("do_not_train") is not True:
        raise ValueError("Expected a locked evaluation-only row")
    family = "omni" if problem_id.startswith("omni_math_") else "medium"
    return {
        "id": problem_id,
        "text": text,
        "source": row.get("source"),
        "difficulty": row.get("difficulty"),
        "family": family,
        "split": "test",
        "do_not_train": True,
        "function_graph": graph,
    }


def export(source: Path, output: Path) -> dict:
    rows = []
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(public_row(json.loads(line)))
    ids = [row["id"] for row in rows]
    if len(rows) != EXPECTED_ROWS or len(set(ids)) != EXPECTED_ROWS:
        raise ValueError("Expected 400 unique evaluation problems")
    families = Counter(row["family"] for row in rows)
    if families != {"medium": 320, "omni": 80}:
        raise ValueError("Medium/Omni family counts differ from the locked set")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return {
        "rows": len(rows),
        "family_counts": dict(families),
        "source_counts": dict(Counter(row["source"] for row in rows)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(export(args.source, args.output), indent=2))


if __name__ == "__main__":
    main()
