"""Recompute mask agreement against an independent reference set.

The paper's protocol keeps refinement and reference separate: the pipeline mask
comes from automatic construction plus the correction applied while the dataset
was built, while the reference mask is drawn afterwards by a *different*
annotator who only sees the normal and the generated image. This tool enforces
nothing about provenance; it only computes the comparison, so the two sets must
be prepared independently beforehand.

Usage::

    python tools/mask_agreement.py \\
        --manifest outputs/loco/masks/masks.jsonl \\
        --reference-root references/loco \\
        --out outputs/eval/mask_agreement.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from clas.evaluation.masks import aggregate, aggregate_by, overlap  # noqa: E402
from clas.utils.image import load_mask, same_size  # noqa: E402
from clas.utils.io import load_jsonl, write_json  # noqa: E402
from clas.utils.log import info, warn  # noqa: E402


def find_reference(mask_path: Path, reference_root: Path) -> Optional[Path]:
    """Locate the reference mask for a pipeline mask.

    Tries, in order, the mirrored relative path, the flat filename and the
    ``_mask`` suffix variants, so different reference-set conventions work.
    """
    candidates = [
        reference_root / mask_path.parent.name / mask_path.name,
        reference_root / mask_path.name,
        reference_root / f"{mask_path.stem.replace('_mask', '')}_mask.png",
        reference_root / f"{mask_path.stem}.png",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True,
                        help="masks.jsonl written by `clas mask`")
    parser.add_argument("--reference-root", required=True)
    parser.add_argument("--out", default="mask_agreement.json")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    records: List[Dict] = list(load_jsonl(args.manifest))
    if args.limit:
        records = records[: args.limit]
    if not records:
        warn("empty manifest")
        return 1

    reference_root = Path(args.reference_root)
    scores = []
    groups: List[str] = []
    per_category: List[str] = []
    missing = 0

    for record in records:
        mask_path = Path(record.get("mask", ""))
        if not mask_path.exists():
            missing += 1
            continue
        reference = find_reference(mask_path, reference_root)
        if reference is None:
            missing += 1
            continue
        predicted = load_mask(mask_path)
        reference_mask = same_size(load_mask(reference),
                                   predicted.shape[1], predicted.shape[0])
        scores.append(overlap(predicted, reference_mask))
        groups.append(str(record.get("dataset", "unknown")))
        per_category.append(f"{record.get('dataset')}/{record.get('anomaly_type')}")

    if not scores:
        warn(f"no reference masks matched ({missing} skipped)")
        return 1

    payload = {
        "n_scored": len(scores),
        "n_missing": missing,
        "overall": aggregate(scores),
        "by_dataset": aggregate_by(scores, groups),
        "by_anomaly_type": aggregate_by(scores, per_category),
    }
    write_json(args.out, payload)

    overall = payload["overall"]
    info(f"{len(scores)} samples ({missing} without a reference)")
    info(f"IoU mean={overall['iou_mean']:.4f} median={overall['iou_median']:.4f} "
         f"Dice={overall['dice_mean']:.4f} "
         f"precision={overall['precision_mean']:.4f} "
         f"recall={overall['recall_mean']:.4f}")
    print(json.dumps(payload, ensure_ascii=False, indent=2)[:1200])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
