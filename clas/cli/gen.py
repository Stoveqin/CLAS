"""``clas gen`` -- generate anomalies and/or normal variants."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import List, Optional

from ..config import load_config
from ..generation.anomaly import AnomalyGenerator
from ..generation.dataset import discover_task_dirs
from ..generation.normal import NormalGenerator
from ..prompts.data_paths import resolve_prompt_library
from ..prompts.library import PromptLibrary
from ..taxonomy import default_taxonomy
from ..utils.log import error, info, section, warn


def _split_csv(value: Optional[str]) -> Optional[List[str]]:
    if not value:
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    if args.normal_root:
        config.normal_root = args.normal_root
    if args.output_root:
        config.output_root = args.output_root
    if args.samples_per_image is not None:
        config.generation.samples_per_image = args.samples_per_image
    if args.normal_variation:
        config.generation.normal_variation = args.normal_variation
    if args.force:
        config.generation.force = True
    config.generation.seed = args.seed

    library_path, dataset = resolve_prompt_library(
        args.library, args.prompts, args.language
    )
    library = PromptLibrary.from_file(
        library_path, dataset=dataset, language=args.language,
        taxonomy=default_taxonomy(),
    )
    info(f"library={library_path.name} dataset={dataset} "
         f"scenes={len(library)} language={library.language}")

    scenes = _split_csv(args.scenes)
    wanted_types = _split_csv(args.types)
    use_judge = not args.no_judge
    rng = random.Random(args.seed)

    # A dry run only prints prompts, so it must work before the dataset has been
    # downloaded. Fall back to the scene names from the library rather than
    # requiring ``train/good`` to exist.
    if args.dry_run and not Path(config.normal_root).is_dir():
        warn(f"dataset root {config.normal_root} not found; printing prompts "
             f"from the library only")
        return _dry_run_library_only(args, library, scenes, wanted_types,
                                     use_judge, rng)

    try:
        tasks = discover_task_dirs(config.normal_root, scenes=scenes,
                                   conditions=args.conditions)
    except FileNotFoundError as exc:
        error(str(exc))
        return 2
    if not tasks:
        error(f"no task directories with train/good under {config.normal_root}")
        return 2

    available = {task.scene for task in tasks}
    unmapped = [scene for scene in available if scene not in library]
    if unmapped:
        warn(f"scenes without prompts will be skipped: {sorted(unmapped)}")
    tasks = [task for task in tasks if task.scene in library]
    if not tasks:
        error("none of the discovered scenes appear in the prompt library")
        return 2

    info(f"{len(tasks)} task director{'y' if len(tasks) == 1 else 'ies'}: "
         f"{[t.name for t in tasks]}")

    if args.dry_run:
        return _dry_run(args, library, tasks, wanted_types, use_judge, rng)

    anomaly_gen = AnomalyGenerator(config, library, rng=rng)
    normal_gen = NormalGenerator(config, library, rng=rng)

    total_accepted = 0
    for task in tasks:
        section(f"{task.name} (scene={task.scene}{', condition=' + task.condition if task.condition else ''})")
        if args.mode in ("anomaly", "both"):
            summary = anomaly_gen.generate_task(
                task,
                anomaly_types=wanted_types,
                samples_per_image=config.generation.samples_per_image,
                max_images=args.max_images,
                use_judge=use_judge,
            )
            total_accepted += sum(summary.values())
            info(f"{task.name}: accepted per type {summary}")
        if args.mode in ("normal", "both"):
            records = normal_gen.generate_task(
                task,
                max_images=args.max_images,
                samples_per_image=config.generation.samples_per_image,
                use_judge=use_judge,
            )
            accepted = sum(1 for record in records if record.passed)
            total_accepted += accepted
            info(f"{task.name}: normals {accepted}/{len(records)} accepted")

    info(f"done; {total_accepted} accepted sample(s) under {config.output_root}")
    return 0


def _dry_run_library_only(args, library: PromptLibrary, scenes, wanted_types,
                          use_judge: bool, rng: random.Random) -> int:
    """Print prompts for scenes named by ``--scenes`` without reading a dataset."""
    targets = list(scenes) if scenes else list(library.scenes)
    if not targets:
        error("the prompt library is empty")
        return 2

    printed_any = False
    for scene_name in targets:
        if scene_name not in library:
            warn(f"unknown scene {scene_name!r}; available: {sorted(library.scenes)}")
            continue
        printed_any = True
        section(f"[dry run] {scene_name}")
        types = wanted_types or library.types(scene_name)
        for anomaly_type in types:
            if anomaly_type not in library.types(scene_name):
                warn(f"unknown type {anomaly_type!r} for {scene_name}; skipping")
                continue
            spec = library.spec(scene_name, anomaly_type)
            print(f"\n  [{anomaly_type}] constraint={spec.constraint or '-'}")
            print(f"  prompts: {spec.render(rng=rng, language=library.language)}")
            print(f"  anomaly_desc: {spec.anomaly_desc}")
        if args.mode in ("normal", "both"):
            from ..generation.prompts import build_normal_prompt

            print("\n  [normal]")
            print("  " + build_normal_prompt(
                scene=scene_name,
                normal_desc=library.normal_desc(scene_name),
                variation_mode=args.normal_variation or "relayout",
                dataset=library.dataset,
                condition="",
                rng=rng,
            ).replace("\n", "\n  "))
    if not printed_any:
        error("no usable scene given")
        return 2
    print(f"\n[dry run] judge={'on' if use_judge else 'off'} "
          f"attempts={1 if not use_judge else 3}")
    return 0


def _dry_run(args, library: PromptLibrary, tasks, wanted_types,
             use_judge: bool, rng: random.Random) -> int:
    """Print the prompts that would be sent, without touching the API."""
    for task in tasks:
        section(f"[dry run] {task.name}")
        types = wanted_types or library.types(task.scene)
        for anomaly_type in types:
            if anomaly_type not in library.types(task.scene):
                warn(f"unknown type {anomaly_type!r}; skipping")
                continue
            spec = library.spec(task.scene, anomaly_type)
            prompt = spec.render(rng=rng, language=library.language)
            constraint = spec.constraint or "-"
            print(f"\n  [{anomaly_type}] constraint={constraint}")
            print(f"  prompts: {prompt}")
            print(f"  anomaly_desc: {spec.anomaly_desc}")
        if args.mode in ("normal", "both"):
            from ..generation.prompts import build_normal_prompt

            print("\n  [normal]")
            print("  " + build_normal_prompt(
                scene=task.scene,
                normal_desc=library.normal_desc(task.scene),
                variation_mode=args.normal_variation or "relayout",
                dataset=library.dataset,
                condition=task.condition,
                rng=rng,
            ).replace("\n", "\n  "))
    print(f"\n[dry run] judge={'on' if use_judge else 'off'} "
          f"attempts={1 if not use_judge else 3}")
    return 0


__all__ = ["run"]
