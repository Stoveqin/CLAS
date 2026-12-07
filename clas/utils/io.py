"""Small I/O helpers: JSONL records, atomic writes and filename hygiene."""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional

_UNSAFE = re.compile(r'[\\/:*?"<>|\s]+')


def safe_name(name: str, replacement: str = "_") -> str:
    """Turn an arbitrary label into a portable directory/file name."""
    cleaned = _UNSAFE.sub(replacement, str(name)).strip(replacement)
    return cleaned or "unnamed"


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def append_jsonl(path: str | Path, record: Dict[str, Any]) -> None:
    """Append one JSON object as a line, creating parent directories."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()


def write_jsonl(path: str | Path, records: Iterable[Dict[str, Any]]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: str | Path) -> Iterator[Dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return iter(())
    def _gen() -> Iterator[Dict[str, Any]]:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    yield json.loads(line)
    return _gen()


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    return list(read_jsonl(path))


def write_json(path: str | Path, payload: Any, indent: int = 2) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=indent)


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def atomic_write_text(path: str | Path, text: str) -> None:
    """Write a text file through a temporary file in the same directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-", text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def existing_stems(directory: str | Path, suffix: str = ".png") -> set[str]:
    """Stems of files already present, used to resume a run."""
    directory = Path(directory)
    if not directory.is_dir():
        return set()
    return {p.stem for p in directory.glob(f"*{suffix}")}


def dedupe(records: Iterable[Dict[str, Any]], key: str) -> List[Dict[str, Any]]:
    """Keep the last record per key (later runs override earlier ones)."""
    table: Dict[Any, Dict[str, Any]] = {}
    for record in records:
        if key in record:
            table[record[key]] = record
    return list(table.values())


def relpath_or_none(path: Optional[str | Path], start: Optional[str | Path] = None) -> Optional[str]:
    """Best-effort relative path for portable metadata records."""
    if path is None:
        return None
    try:
        return str(Path(path).resolve().relative_to(Path(start).resolve())) if start else str(path)
    except (ValueError, OSError):
        return str(path)


__all__ = [
    "safe_name",
    "ensure_dir",
    "append_jsonl",
    "write_jsonl",
    "read_jsonl",
    "load_jsonl",
    "write_json",
    "read_json",
    "atomic_write_text",
    "existing_stems",
    "dedupe",
    "relpath_or_none",
]
