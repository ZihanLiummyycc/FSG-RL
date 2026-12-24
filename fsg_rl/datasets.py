"""Dataset loading for algorithmic mathematics problems."""

from __future__ import annotations

from hashlib import sha256
import json
import random
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Dict, Iterable, List

from .schemas import JsonDict, Problem


class DatasetError(ValueError):
    """Raised when a configured dataset cannot be parsed or validated."""


def problem_id_suffix(problem: str) -> str:
    """Keep problem IDs compatible with the released graphs and trajectories."""
    return sha256(problem.encode("utf-8")).hexdigest()[:16]


def sampling_key(value: str, seed: int) -> bytes:
    """Preserve the seeded ordering used to select the released splits."""
    return sha256(f"{seed}:{value}".encode("utf-8")).digest()


def check_training_record(row: JsonDict) -> None:
    metadata = row.get("metadata", {})
    if not isinstance(metadata, dict):
        raise DatasetError("Expected training metadata to be an object")
    if (
        row.get("split") in ("locked_test", "locked_test_candidate")
        or row.get("do_not_train")
        or metadata.get("do_not_train")
        or metadata.get("locked_evaluation")
    ):
        raise DatasetError(f"Cannot train on evaluation-only record {row.get('id')!r}")


def load_dataset(config: Dict[str, Any], *, for_training: bool = False) -> List[Problem]:
    section = config.get("dataset", {})
    raw_path = section.get("algorithm_problem_dataset_path")
    if not raw_path:
        raise DatasetError("dataset.algorithm_problem_dataset_path is required")
    path = Path(str(raw_path)).expanduser()
    if not path.is_file():
        raise DatasetError(f"Dataset file does not exist: {path}")

    # Keep the original indices for deterministic fallback IDs after filtering.
    split = section.get("split")
    rows = [
        (index, row)
        for index, row in enumerate(_read_records(path))
        if not split or str(row.get("split", "train")) == split
    ]
    if section.get("shuffle", False):
        random.Random(int(section.get("seed", 42))).shuffle(rows)
    offset = int(section.get("offset", 0))
    if offset < 0:
        raise DatasetError("dataset.offset must be non-negative")
    if offset:
        rows = rows[offset:]
    limit = section.get("limit")
    if limit is not None:
        rows = rows[: int(limit)]
    if not rows:
        raise DatasetError(f"No problems remained after loading/filtering {path}")

    problems = []
    for index, row in rows:
        if for_training:
            check_training_record(row)
        problems.append(Problem.from_dict(_normalize_problem(row, index)))
    return problems


def load_json_records(path: Path) -> List[JsonDict]:
    return list(_read_records(path))


def read_jsonl(path: Path, *, missing_ok: bool = False) -> List[JsonDict]:
    """Read JSON objects, allowing absent files only for optional checkpoints."""
    try:
        return list(_iter_jsonl(path))
    except FileNotFoundError:
        if missing_ok:
            return []
        raise


def _iter_jsonl(path: Path) -> Iterable[JsonDict]:
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetError(f"Invalid JSONL at {path}:{line_number}") from exc
            if not isinstance(value, dict):
                raise DatasetError(f"Expected JSON object at {path}:{line_number}")
            yield value


def write_jsonl(path: Path, records: Iterable[JsonDict]) -> None:
    """Replace the destination only after all records have been written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False)
    try:
        with temporary as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        Path(temporary.name).replace(path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)


def _read_records(path: Path) -> Iterable[JsonDict]:
    if path.suffix.lower() == ".jsonl":
        yield from _iter_jsonl(path)
        return

    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if isinstance(value, dict):
        value = value.get("data", value.get("problems"))
    if not isinstance(value, list):
        raise DatasetError(f"JSON dataset must be a list or contain data/problems: {path}")
    for index, row in enumerate(value):
        if not isinstance(row, dict):
            raise DatasetError(f"Expected object at index {index} in {path}")
        yield row


def _normalize_problem(row: JsonDict, index: int) -> JsonDict:
    problem_id = row.get("id", row.get("problem_id", row.get("uid", f"problem-{index}")))
    text = row.get("text", row.get("problem", row.get("question")))
    answer = row.get("gold_answer", row.get("answer", row.get("final_answer")))
    if not isinstance(text, str) or not text.strip():
        raise DatasetError(f"Problem {problem_id!r} has no non-empty text/question field")
    if answer is None:
        raise DatasetError(f"Problem {problem_id!r} has no gold answer")
    metadata = dict(row.get("metadata", {}))
    for key in ("subject", "difficulty", "source", "solution"):
        if key in row and key not in metadata:
            metadata[key] = row[key]
    return {
        "id": str(problem_id),
        "text": text.strip(),
        "gold_answer": str(answer),
        "split": str(row.get("split", "train")),
        "metadata": metadata,
    }
