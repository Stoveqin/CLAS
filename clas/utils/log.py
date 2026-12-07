"""Minimal console helpers: consistent prefixes and a quiet/verbose switch."""

from __future__ import annotations

import sys
from typing import Any

_QUIET = False


def set_quiet(quiet: bool) -> None:
    global _QUIET
    _QUIET = bool(quiet)


def is_quiet() -> bool:
    return _QUIET


def _emit(prefix: str, message: Any, stream) -> None:
    if _QUIET:
        return
    print(f"{prefix} {message}", file=stream, flush=True)


def info(message: Any) -> None:
    _emit("[clas]", message, sys.stdout)


def step(message: Any) -> None:
    _emit("[clas]", message, sys.stdout)


def success(message: Any) -> None:
    _emit("[ ok ]", message, sys.stdout)


def warn(message: Any) -> None:
    _emit("[warn]", message, sys.stderr)


def error(message: Any) -> None:
    _emit("[fail]", message, sys.stderr)


def detail(message: Any) -> None:
    """Verbose per-sample diagnostics; suppressed by ``set_quiet(True)``."""
    if _QUIET:
        return
    print(f"       {message}", file=sys.stdout, flush=True)


def section(title: str, width: int = 72) -> None:
    """Print a section header so long runs stay readable."""
    if _QUIET:
        return
    print(f"\n{'=' * width}\n{title}\n{'=' * width}", file=sys.stdout, flush=True)


__all__ = [
    "set_quiet",
    "is_quiet",
    "info",
    "step",
    "success",
    "warn",
    "error",
    "detail",
    "section",
]
