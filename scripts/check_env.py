"""Validate the install and print the resolved configuration.

Run this first on a new machine::

    python scripts/check_env.py

It reports which optional dependency groups are available (core, metrics,
masking) and whether the credentials needed by the chosen stage are set. It
never prints a key, only whether it exists.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

OK = "ok  "
MISSING = "MISSING"

CORE = ("numpy", "PIL", "cv2", "scipy", "sklearn", "yaml", "requests")
METRICS = ("torch", "torchvision", "lpips")
EXTRA = ("skimage", "pytest")


def has(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def main() -> int:
    print(f"python {sys.version.split()[0]}  ({sys.executable})")

    problems = 0
    print("\ncore dependencies")
    for module in CORE:
        state = OK if has(module) else MISSING
        if not has(module) and module != "cv2":
            problems += 1
        print(f"  {module:<12} {state}")

    print("\nmetric dependencies (needed for LPIPS / FID / KID)")
    for module in METRICS:
        state = OK if has(module) else "optional"
        print(f"  {module:<12} {state}")

    print("\nmask dependencies")
    state = OK if has("torch") else "optional"
    print(f"  {'torch':<12} {state}")
    state = OK if has("sam3") else "install from the official repo"
    print(f"  {'sam3':<12} {state}")

    print("\ntest dependencies")
    for module in EXTRA:
        state = OK if has(module) else "optional"
        print(f"  {module:<12} {state}")

    print("\ncredentials")
    for name in ("CLAS_EDIT_API_KEY", "CLAS_JUDGE_API_KEY"):
        present = bool(os.environ.get(name, "").strip())
        print(f"  {name:<18} {OK if present else 'not set'}")
    for name in ("CLAS_EDIT_BASE_URL", "CLAS_JUDGE_BASE_URL"):
        value = os.environ.get(name, "").strip()
        print(f"  {name:<18} {value or '(default)'}")

    print("\nbundled data")
    try:
        from clas.prompts.library import DATA_DIR

        for path in sorted(DATA_DIR.glob("*.json")):
            print(f"  {path.name:<24} {path.stat().st_size:>8} bytes")
    except Exception as exc:  # pragma: no cover - broken install
        print(f"  cannot import clas: {exc}")
        problems += 1

    print("\nconfiguration")
    try:
        from clas.config import CLASConfig

        config = CLASConfig()
        print(f"  edit model      {config.edit.model} @ {config.edit.base_url}")
        print(f"  judge model     {config.judge.model} @ {config.judge.base_url}")
        print(f"  retries (K)     {config.generation.max_regenerations}")
        print(f"  mask checkpoint {config.masking.checkpoint}")
    except Exception as exc:  # pragma: no cover
        print(f"  cannot load defaults: {exc}")
        problems += 1

    print(f"\n{problems} blocking problem(s)")
    return 0 if problems == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
