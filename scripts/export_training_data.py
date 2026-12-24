#!/usr/bin/env python3
"""Strip private implementations and audits from GRPO training records."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


PRIVATE_KEYS = {
    "verifier_annotation", "verifier_execution_audit", "verifier_implementations",
    "reference_code", "mutant_code", "reference_solution", "tagged_solution",
    "reference_implementation", "mutant_implementation",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _strip_private(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _strip_private(child)
            for key, child in value.items() if key not in PRIVATE_KEYS
        }
    if isinstance(value, list):
        return [_strip_private(child) for child in value]
    return value


def training_row(row: dict) -> dict:
    metadata = row.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError("Missing training metadata")
    if (
        row.get("split", "train") != "train"
        or row.get("do_not_train")
        or metadata.get("do_not_train")
        or metadata.get("locked_evaluation")
    ):
        raise ValueError("Cannot export evaluation or non-training records as training data")
    if not isinstance(metadata.get("function_graph"), dict):
        raise ValueError("Missing public function graph")
    if not isinstance(metadata.get("verification_graph"), dict):
        raise ValueError("Missing training verification graph")
    answer = row.get("gold_answer")
    if not row.get("id") or not row.get("text") or answer is None or not str(answer).strip():
        raise ValueError("Missing training problem, question, or answer")
    return _strip_private(row)


def export(source: Path, output: Path, expected_rows: int) -> dict:
    if output.exists():
        raise FileExistsError(output)
    rows = []
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(training_row(json.loads(line)))
    ids = [row["id"] for row in rows]
    if len(rows) != expected_rows or len(set(ids)) != expected_rows:
        raise ValueError(f"Expected {expected_rows} unique training records")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return {
        "records": len(rows),
        "source_sha256": sha256(source),
        "export_sha256": sha256(output),
        "annotation_audits_removed": True,
        "training_verification_graph_retained": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--expected-rows", required=True, type=int)
    args = parser.parse_args()
    print(json.dumps(export(args.source, args.output, args.expected_rows), indent=2))


if __name__ == "__main__":
    main()
