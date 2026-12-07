"""``clas mask`` -- build pixel-level masks for generated samples."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

from ..config import load_config
from ..masking.builder import MaskBuilder
from ..utils.io import write_json
from ..utils.log import error, info, section, warn


def _discover_metadata(root: str | Path) -> List[Path]:
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(root.rglob("metadata*.jsonl"))


def run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    if args.normal_root:
        config.normal_root = args.normal_root
    if args.mask_root:
        config.mask_root = args.mask_root
    if args.checkpoint:
        config.masking.checkpoint = args.checkpoint
    if args.device:
        config.masking.device = args.device
    if args.no_overlay:
        config.masking.save_overlay = False

    if args.metadata:
        metadata_files = [Path(p) for p in args.metadata.split(",") if p.strip()]
    else:
        metadata_files = _discover_metadata(config.output_root)
    if not metadata_files:
        error(f"no metadata*.jsonl found under {config.output_root}; "
              f"run `clas gen` first or pass --metadata")
        return 2

    section(f"building masks for {len(metadata_files)} metadata file(s)")
    builder = MaskBuilder(config, enhance_for_sam=not args.no_enhance)

    all_records = []
    for path in metadata_files:
        if not path.exists():
            warn(f"missing metadata file: {path}")
            continue
        info(f"processing {path}")
        records = builder.build_from_metadata(
            path,
            normal_root=config.normal_root,
            out_root=config.mask_root,
            max_images=args.max_images,
            only_passed=args.only_passed,
            condition=args.condition,
        )
        all_records.extend(records)

    if not all_records:
        warn("no masks were produced")
        return 1

    empty = sum(1 for record in all_records if record.empty)
    summary = {
        "n_masks": len(all_records),
        "n_empty": empty,
        "mean_area_fraction": round(
            sum(record.covered for record in all_records) / len(all_records), 5
        ),
        "by_strategy": _count_by(record.strategy for record in all_records),
        "by_dataset": _count_by(record.dataset for record in all_records),
    }
    write_json(Path(config.mask_root) / "mask_summary.json", summary)
    info(f"{summary['n_masks']} masks ({empty} empty) -> {config.mask_root}")
    if empty:
        warn(f"{empty} mask(s) are empty; check the strategy map for those types")
    return 0


def _count_by(values) -> dict:
    counts: dict = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


__all__ = ["run"]
