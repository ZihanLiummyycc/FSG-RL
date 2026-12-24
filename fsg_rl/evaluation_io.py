"""Shared decoding defaults and resume checks for evaluation scripts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from .datasets import read_jsonl


def file_info(path: Path) -> dict[str, Any]:
    path = path.expanduser().resolve()
    info = path.stat()
    return {"path": str(path), "size": info.st_size, "mtime_ns": info.st_mtime_ns}


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def check_resume(
    settings_path: Path, settings: dict[str, Any], result_paths: Iterable[Path], *, resume: bool
) -> None:
    if settings_path.exists():
        if not resume:
            raise FileExistsError(f"Use --resume for an existing evaluation: {settings_path}")
        if json.loads(settings_path.read_text(encoding="utf-8")) != settings:
            raise ValueError(f"Evaluation settings or inputs changed: {settings_path}")
        return
    if any(path.exists() for path in result_paths):
        raise ValueError(f"Existing results have no matching settings: {settings_path}")
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(settings_path, settings)


def saved_rows(
    path: Path, ids: list[str], *, retry_errors: bool = False, **expected: str,
) -> dict[str, dict[str, Any]]:
    allowed = set(ids)
    saved = {}
    for row in read_jsonl(path, missing_ok=True):
        key = row.get("id")
        if not isinstance(key, str) or key not in allowed or key in saved:
            raise ValueError(f"Unknown or duplicate result ID in {path}: {key!r}")
        for field, value in expected.items():
            if row.get(field) != value:
                raise ValueError(f"Saved {field} mismatch for {key!r} in {path}")
        saved[key] = row
    if retry_errors:
        return {key: row for key, row in saved.items() if row.get("status") != "error"}
    return saved


def _model_path(value: str) -> str:
    if not value.strip():
        raise ValueError("Model and adapter names must be nonempty")
    path = Path(value).expanduser()
    if path.is_dir():
        return str(path.resolve())
    if path.exists() or value.startswith(("/", ".", "~")):
        raise ValueError(f"Expected a local model directory: {path}")
    return value


def evaluation_config(
    base_model: str, adapter: str, max_new_tokens: int, seed: int,
    *, base_revision: str | None = None, adapter_revision: str | None = None,
) -> dict[str, Any]:
    policy = {
        "backend": "transformers", "model_name_or_path": _model_path(base_model),
        "adapter_name_or_path": _model_path(adapter), "dtype": "bfloat16",
        "device_map": "auto", "quantization": "4bit", "trust_remote_code": False,
    }
    if base_revision:
        policy["revision"] = base_revision
    if adapter_revision:
        policy["adapter_revision"] = adapter_revision
    return {
        "policy": policy,
        "rollout": {
            "max_new_tokens": max_new_tokens, "temperature": 0.0, "top_p": 0.95,
            "do_sample": False, "enable_thinking": False, "repetition_penalty": 1.0, "seed": seed,
        },
    }
