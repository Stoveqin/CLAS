"""``clas prompts`` -- inspect the bundled prompt libraries and taxonomy."""

from __future__ import annotations

import argparse
import json
from typing import Dict

from ..prompts.data_paths import resolve_prompt_library
from ..prompts.library import PromptLibrary
from ..taxonomy import CONSTRAINT_CLASSES, default_taxonomy
from ..utils.log import section, warn


def run(args: argparse.Namespace) -> int:
    path, dataset = resolve_prompt_library(args.library, None, args.language)
    taxonomy = default_taxonomy()
    library = PromptLibrary.from_file(path, dataset=dataset,
                                      language=args.language, taxonomy=taxonomy)

    if args.json:
        print(json.dumps(library.to_dict(), ensure_ascii=False, indent=2))
        return 0

    section(f"{path.name}  (dataset={dataset}, scenes={len(library)})")
    scenes = [library.scene(args.scene)] if args.scene else list(library)
    for scene in scenes:
        print(f"\n{scene.name}")
        print(f"  normal: {scene.normal_desc}")
        counts: Dict[str, int] = {}
        for spec in scene.anomalies.values():
            constraint = spec.constraint or "unmapped"
            counts[constraint] = counts.get(constraint, 0) + 1
        print("  constraint coverage: "
              + ", ".join(f"{name}={count}" for name, count in sorted(counts.items())))
        for spec in scene.anomalies.values():
            print(f"    - {spec.type:<40} [{spec.constraint or '-'}]")
            print(f"      anomaly: {spec.anomaly_desc[:110]}")
            if spec.prompts:
                print(f"      edit   : {spec.prompts[0][:110]}")

    unmapped = [f"{scene.name}/{spec.type}"
                for scene in library for spec in scene.anomalies.values()
                if spec.constraint is None]
    if unmapped:
        warn(f"{len(unmapped)} anomaly type(s) have no constraint mapping: {unmapped[:6]}")
    print("\nconstraint classes: " + ", ".join(CONSTRAINT_CLASSES))
    print(f"mapped entries: {len(taxonomy)}")
    return 0


__all__ = ["run"]
