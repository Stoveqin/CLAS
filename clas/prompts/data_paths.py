"""Resolving where bundled data files live.

Prompt libraries and the strategy map ship inside the package. This module gives
one place that answers "which file does ``--library mvtec_loco`` mean", so the
CLI and the library API cannot drift apart.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

from .library import DATA_DIR

#: ``--library`` name -> (filename stem, dataset label).
LIBRARY_ALIASES = {
    "mvtec_loco": ("mvtec_loco", "LOCO"),
    "loco": ("mvtec_loco", "LOCO"),
    "vid_ad": ("vid_ad", "VID-AD"),
    "vidad": ("vid_ad", "VID-AD"),
}


def resolve_prompt_library(
    library: str,
    explicit_path: Optional[str] = None,
    language: str = "en",
) -> Tuple[Path, str]:
    """Return ``(path, dataset)`` for a library name or an explicit file."""
    if explicit_path:
        path = Path(explicit_path)
        if not path.exists():
            raise FileNotFoundError(f"Prompt library not found: {path}")
        dataset = LIBRARY_ALIASES.get(library, (library, library))[1]
        return path, dataset

    key = library.lower()
    if key not in LIBRARY_ALIASES:
        raise ValueError(
            f"Unknown library {library!r}; expected one of {sorted(LIBRARY_ALIASES)} "
            f"or pass an explicit path."
        )
    stem, dataset = LIBRARY_ALIASES[key]
    path = DATA_DIR / f"{stem}.{language}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Bundled library {path.name} is missing; available: "
            f"{[p.name for p in DATA_DIR.glob('*.json')]}"
        )
    return path, dataset


def dataset_from_library(path: str | Path) -> str:
    """Guess the dataset label from a library filename."""
    stem = Path(path).stem.lower()
    if "loco" in stem:
        return "LOCO"
    if "vid" in stem:
        return "VID-AD"
    return "custom"


__all__ = ["LIBRARY_ALIASES", "resolve_prompt_library", "dataset_from_library", "DATA_DIR"]
