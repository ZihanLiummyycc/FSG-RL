from __future__ import annotations

import hashlib
from pathlib import Path
import re
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_identity(value: str, revision: str | None = None) -> dict[str, Any]:
    path = Path(value).expanduser()
    if path.exists():
        if not path.is_dir():
            raise ValueError(f"Model artifacts must be directories: {path}")
        files = sorted(
            item for item in path.rglob("*")
            if item.is_file()
            and item.suffix in {".json", ".safetensors", ".bin", ".model", ".jinja", ".txt", ".tiktoken"}
            and not item.name.startswith("optimizer")
            and ".cache" not in item.relative_to(path).parts
        )
        if not any(item.suffix in {".safetensors", ".bin"} for item in files):
            raise ValueError(f"No model or adapter weights found: {path}")
        return {"path": str(path.resolve()), "files": {
            str(item.relative_to(path)): sha256(item) for item in files
        }}
    if value.startswith(("/", ".", "~")):
        raise FileNotFoundError(value)
    if not revision or re.fullmatch(r"[0-9a-fA-F]{40}", revision) is None:
        raise ValueError(f"Remote model {value!r} needs an explicit 40-character commit revision")
    return {"hub_id": value, "revision": revision.lower()}


def code_hashes(script: Path) -> dict[str, str]:
    script = script.resolve()
    root = script.parents[1]
    files = [script, *sorted((root / "fsg_rl").glob("*.py"))]
    return {str(path.relative_to(root)): sha256(path) for path in files}


def pinned_policy(config: dict[str, Any], base: dict[str, Any], adapter: dict[str, Any]) -> dict[str, Any]:
    policy = dict(config)
    for identity, path_key, revision_key in (
        (base, "model_name_or_path", "revision"),
        (adapter, "adapter_name_or_path", "adapter_revision"),
    ):
        if "path" in identity:
            policy[path_key] = identity["path"]
        else:
            policy[path_key] = identity["hub_id"]
            policy[revision_key] = identity["revision"]
    return policy
