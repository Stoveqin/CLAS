"""``clas quality`` -- LPIPS / FID / KID against a real reference set."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np

from ..evaluation.quality import (
    InceptionFeatures,
    MetricConfig,
    load_lpips,
    lpips_pairs,
    set_metrics,
)
from ..utils.image import iter_images, load_rgb
from ..utils.io import write_json
from ..utils.log import error, info, section, warn


def _load_images(directory: str, resolution: int, limit: int = 0) -> List[np.ndarray]:
    images: List[np.ndarray] = []
    for path in iter_images(directory):
        array = np.asarray(load_rgb(path).resize((resolution, resolution)))
        images.append(array)
        if limit and len(images) >= limit:
            break
    return images


def _pairwise(directory_a: str, directory_b: str, resolution: int, limit: int = 0):
    """Pair images by filename stem, in sorted order."""
    files_a = list(iter_images(directory_a))
    files_b = {path.stem: path for path in iter_images(directory_b)}
    pairs = []
    for path_a in files_a:
        path_b = files_b.get(path_a.stem)
        if path_b is None:
            continue
        first = np.asarray(load_rgb(path_a).resize((resolution, resolution)))
        second = np.asarray(load_rgb(path_b).resize((resolution, resolution)))
        pairs.append((first, second))
        if limit and len(pairs) >= limit:
            break
    return pairs


def run(args: argparse.Namespace) -> int:
    resolution = int(args.resolution)
    section(f"quality: synthetic={args.synthetic} real={args.real}")

    real = _load_images(args.real, resolution, args.limit)
    synthetic = _load_images(args.synthetic, resolution, args.limit)
    if len(real) < 2 or len(synthetic) < 2:
        error(f"need at least 2 images per side, got real={len(real)} "
              f"synthetic={len(synthetic)}")
        return 2

    info(f"real={len(real)} synthetic={len(synthetic)} at {resolution}x{resolution}")

    extractor = InceptionFeatures(device=args.device, resolution=resolution)
    metrics = set_metrics(real, synthetic, extractor=extractor,
                          device=args.device, resolution=resolution)
    payload = {"lpips": None, **metrics.to_dict()}
    info(f"FID={payload['fid']} KID={payload['kid']}")

    # LPIPS is pairwise, so it needs matching stems on both sides.
    try:
        pairs = _pairwise(args.synthetic, args.real, resolution, args.limit)
        if pairs:
            model = load_lpips(args.device)
            config = MetricConfig(resolution=resolution, device=args.device)
            payload["lpips"] = round(
                lpips_pairs(model, pairs, config), 5
            )
            payload["lpips_n_pairs"] = len(pairs)
            info(f"LPIPS={payload['lpips']} over {len(pairs)} pair(s)")
    except ImportError as exc:
        warn(f"LPIPS skipped: {exc}")

    out = Path(args.out or "outputs/eval/quality.json")
    write_json(out, payload)
    info(f"wrote {out}")
    return 0


__all__ = ["run"]
