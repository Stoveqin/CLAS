"""Audit the bundled prompt libraries before a release.

Checks that are cheap and catch the mistakes that actually happen:

* every anomaly type has a prompt and an anomaly description;
* every type maps to exactly one of the seven constraint families;
* the two language variants of a library agree on structure;
* prompts that use ``{color}`` / ``{count}`` keep their placeholders through
  translation;
* every prompt actually states a negative constraint (otherwise the ablation has
  nothing to remove and the paper's claim is unsupported);
* no prompt looks like it asks for a mask or a composite image.

Exit code is non-zero when an error is found, so it can gate CI.

Usage::

    python tools/audit_prompts.py            # audit everything
    python tools/audit_prompts.py --strict   # warnings are errors too
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from clas.prompts.library import PromptLibrary  # noqa: E402
from clas.prompts.negative import strip_negative  # noqa: E402
from clas.taxonomy import CONSTRAINT_CLASSES, MIXED_CLASS, default_taxonomy  # noqa: E402

SLOT_RE = re.compile(r"\{(\w+)\}")
FORBIDDEN = ("black-and-white mask", "side-by-side", "grayscale mask",
             "watermark", "黑白掩码", "拼接图")

errors: List[str] = []
warnings: List[str] = []


def error(message: str) -> None:
    errors.append(message)


def warn(message: str) -> None:
    warnings.append(message)


def audit_library(name: str, language: str) -> PromptLibrary:
    taxonomy = default_taxonomy()
    library = PromptLibrary.bundled(name, language=language, taxonomy=taxonomy)
    label = f"{name}.{language}"

    for scene in library:
        for spec in scene.anomalies.values():
            where = f"{label}:{scene.name}/{spec.type}"
            if not spec.prompts:
                error(f"{where} has no prompt")
                continue
            if not spec.anomaly_desc.strip():
                error(f"{where} has no anomaly description")
            if spec.constraint is None:
                error(f"{where} has no constraint mapping")
            elif spec.constraint not in CONSTRAINT_CLASSES + (MIXED_CLASS,):
                error(f"{where} maps to an unknown class {spec.constraint!r}")

            for prompt in spec.prompts:
                if not prompt.strip():
                    error(f"{where} has an empty prompt")
                lowered = prompt.lower()
                for phrase in FORBIDDEN:
                    if phrase in lowered:
                        error(f"{where} asks for {phrase!r}, which must never reach the editor")

                stripped = strip_negative(prompt)
                if stripped.n_removed == 0:
                    # Compound ``Mix`` prompts describe two simultaneous errors and
                    # deliberately carry no preservation clause, so they are exempt.
                    if spec.constraint == MIXED_CLASS:
                        continue
                    warn(f"{where} states no negative constraint; the ablation arm "
                         f"would be identical to the full arm")

    return library


def compare_languages(name: str, en: PromptLibrary, zh: PromptLibrary) -> None:
    if set(en.scenes) != set(zh.scenes):
        error(f"{name}: scene sets differ between languages: "
              f"{sorted(set(en.scenes) ^ set(zh.scenes))}")
        return
    for scene_name, scene in en.scenes.items():
        other = zh.scenes[scene_name]
        if len(scene) != len(other):
            error(f"{name}/{scene_name}: {len(scene)} English types vs "
                  f"{len(other)} Chinese types")
        for spec in scene.anomalies.values():
            if spec.type_zh and spec.type_zh not in other.anomalies:
                error(f"{name}/{scene_name}: Chinese type {spec.type_zh!r} is missing")
                continue
            counterpart = other.anomalies.get(spec.type_zh or spec.type)
            if counterpart is None:
                continue
            for prompt, translated in zip(spec.prompts, counterpart.prompts):
                if SLOT_RE.findall(prompt) != SLOT_RE.findall(translated):
                    error(f"{name}/{scene_name}/{spec.type}: placeholders differ "
                          f"({SLOT_RE.findall(prompt)} vs {SLOT_RE.findall(translated)})")


def coverage_report(libraries: Dict[str, PromptLibrary]) -> List[str]:
    counts: Dict[str, int] = {name: 0 for name in CONSTRAINT_CLASSES + (MIXED_CLASS,)}
    rows: List[str] = ["| dataset | scene | type | constraint |", "|---|---|---|---|"]
    for dataset, library in libraries.items():
        for scene in library:
            for spec in scene.anomalies.values():
                counts[spec.constraint or "unmapped"] = counts.get(spec.constraint or "unmapped", 0) + 1
                rows.append(f"| {dataset} | {scene.name} | {spec.type} | "
                            f"{spec.constraint or '—'} |")
    summary = ["| constraint | anomaly types |", "|---|---|"]
    for name, value in counts.items():
        summary.append(f"| {name} | {value} |")
    return summary + [""] + rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true",
                        help="treat warnings as errors")
    parser.add_argument("--coverage", action="store_true",
                        help="print the full type-to-constraint table")
    args = parser.parse_args()

    libraries: Dict[str, PromptLibrary] = {}
    for name in ("mvtec_loco", "vid_ad"):
        for language in ("en", "zh"):
            try:
                libraries[f"{name}.{language}"] = audit_library(name, language)
            except FileNotFoundError as exc:
                error(str(exc))
        if f"{name}.en" in libraries and f"{name}.zh" in libraries:
            compare_languages(name, libraries[f"{name}.en"], libraries[f"{name}.zh"])

    if args.coverage:
        print("\n".join(coverage_report({
            "LOCO": libraries["mvtec_loco.en"],
            "VID-AD": libraries["vid_ad.en"],
        })))

    for message in warnings:
        print(f"[warn] {message}")
    for message in errors:
        print(f"[error] {message}")

    print(f"\n{len(errors)} error(s), {len(warnings)} warning(s) "
          f"across {len(libraries)} libraries")
    if errors or (args.strict and warnings):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
