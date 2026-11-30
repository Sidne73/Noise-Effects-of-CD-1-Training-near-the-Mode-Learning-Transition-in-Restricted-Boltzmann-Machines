"""Atomic artifact writes and provenance for reproducible runs."""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import tempfile

from . import config


def check_output_path(path: Path) -> None:
    """Keep CLI output paths outside the reference data trees."""
    resolved = path.resolve()
    protected = (config.REPO_ROOT / "data", config.ARCHIVE_DIR, config.ANALYSES_DIR)
    if any(resolved.is_relative_to(root.resolve()) for root in protected):
        raise ValueError(f"Output path is inside a reference data directory: {path}")


@contextmanager
def atomic_output(path: Path, *, signature=None):
    """Replace the destination on success and, if provided, record its signature."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        yield temporary
        digest = file_hash(temporary) if signature is not None else None
        temporary.replace(path)
        if digest is not None:
            write_json(_completion_path(path), {"signature": _signature_hash(signature), "sha256": digest})
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, obj, *, indent: int | None = None, signature=None) -> None:
    """Write standard JSON. Represent explicitly missing values as None."""
    with atomic_output(path, signature=signature) as temporary:
        temporary.write_text(json.dumps(obj, indent=indent, allow_nan=False) + "\n", encoding="utf-8")


def file_hash(path: Path) -> str:
    """Return the SHA-256 of one artifact."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@lru_cache(maxsize=1)
def source_hash() -> str:
    """Identify the numerical package sources even in a release without Git metadata."""
    files = sorted(Path(__file__).parent.glob("*.py"))
    manifest = "\n".join(f"{file_hash(path)}  {path.name}" for path in files)
    return hashlib.sha256(manifest.encode("utf-8")).hexdigest()


def _completion_path(path: Path) -> Path:
    return path.parent / ".completed" / f"{path.name}.json"


def _signature_hash(signature) -> str:
    encoded = json.dumps(signature, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def artifact_is_current(path: Path, signature) -> bool:
    """Only resume artifacts whose content and run arguments match a successful write."""
    try:
        record = json.loads(_completion_path(path).read_text(encoding="utf-8"))
        return record == {"signature": _signature_hash(signature), "sha256": file_hash(path)}
    except (OSError, ValueError):
        return False


