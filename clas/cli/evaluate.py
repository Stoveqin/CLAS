"""``clas eval`` -- mask agreement, constraint fidelity, locality, screening."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

from ..evaluation.fidelity import FidelityConfig, fidelity_score
from ..evaluation.locality import locality
from ..evaluation.masks import aggregate, aggregate_by, overlap
from ..evaluation.screening import screening_table
from ..utils.image import load_mask, same_size
from ..utils.io import load_jsonl, write_json
from ..utils.log import error, info, section, warn


def _collect(records_files: List[str]) -> List[Dict]:
    rows: List[Dict] = []
    for path in records_files:
        if not Path(path).exists():
            warn(f"missing records file: {path}")
            continue
        rows.extend(load_jsonl(path))
    return rows


def _reference_for(record: Dict, reference_root: Optional[str]) -> Optional[Path]:
    if not reference_root:
        return None
    mask_path = Path(record["mask"])
    candidate = Path(reference_root) / mask_path.parent.name / mask_path.name
    if candidate.exists():
        return candidate
    candidate = Path(reference_root) / mask_path.name
    return candidate if candidate.exists() else None


def run(args: argparse.Namespace) -> int:
    from ..config import load_config

    config = load_config(args.config)
    if not args.records:
        error("--records is required (comma-separated metadata/mask JSONL)")
        return 2

    records = _collect([p for p in args.records.split(",") if p.strip()])
    if args.limit:
        records = records[: args.limit]
    if not records:
        error("no records loaded")
        return 2

    section(f"evaluating {len(records)} record(s)")

    # -- mask agreement (only when a reference mask exists) ----------------
    agreement_rows = []
    groups = []
    if args.reference_root:
        for record in records:
            reference = _reference_for(record, args.reference_root)
            mask_file = record.get("mask")
            if reference is None or not mask_file or not Path(mask_file).exists():
                continue
            predicted = load_mask(mask_file)
            reference_mask = same_size(load_mask(reference),
                                       predicted.shape[1], predicted.shape[0])
            agreement_rows.append(overlap(predicted, reference_mask))
            groups.append(record.get("dataset", "unknown"))
        if agreement_rows:
            info(f"mask agreement on {len(agreement_rows)} sample(s)")
        else:
            warn("no reference masks matched; skipping the agreement block")
    else:
        warn("no --reference-root given; skipping mask agreement")

    # -- constraint fidelity ----------------------------------------------
    fidelity_rows = []
    lpips_model = None
    if args.lpips:
        from ..evaluation.quality import load_lpips

        lpips_model = load_lpips(config.masking.device)

    for record in records:
        source = record.get("source") or record.get("image")
        image = record.get("image")
        mask_file = record.get("mask")
        if not image or not Path(image).exists():
            continue
        if not source or not Path(source).exists():
            continue
        score = fidelity_score(
            source, image,
            mask_file if mask_file and Path(mask_file).exists() else None,
            config=FidelityConfig(),
            want_lpips=args.lpips,
            lpips_model=lpips_model,
        )
        if score is None:
            continue
        score["dataset"] = record.get("dataset", "unknown")
        score["constraint"] = record.get("constraint")
        score["anomaly_type"] = record.get("anomaly_type")
        fidelity_rows.append(score)
        loc = locality(source, image)
        if loc:
            loc["dataset"] = record.get("dataset")
            loc["constraint"] = record.get("constraint")
            fidelity_rows[-1]["locality"] = loc

    # -- assemble ----------------------------------------------------------
    payload = {
        "n_records": len(records),
        "mask_agreement": aggregate(agreement_rows) if agreement_rows else None,
        "mask_agreement_by_dataset": (
            aggregate_by(agreement_rows, groups) if agreement_rows else None
        ),
        "fidelity": _summarise_fidelity(fidelity_rows),
        "screening": screening_table(records, "category"),
    }

    out = Path(args.out or "outputs/eval/summary.json")
    write_json(out, payload)
    info(f"wrote {out}")
    _print_summary(payload)
    return 0


def _summarise_fidelity(rows: List[Dict]) -> Optional[Dict]:
    if not rows:
        return None
    keys = ("ssim_non_target", "psnr_non_target", "ssim_full", "leak_out_ratio",
            "change_in_target", "ssim_in_target", "psnr_in_target",
            "target_area_ratio", "lpips_full")
    out: Dict[str, object] = {"n": len(rows)}
    for key in keys:
        values = [row[key] for row in rows if key in row and row[key] is not None]
        if not values:
            continue
        out[key] = round(sum(values) / len(values), 5)

    by_constraint: Dict[str, Dict[str, float]] = {}
    for row in rows:
        constraint = row.get("constraint") or "unknown"
        bucket = by_constraint.setdefault(constraint, {})
        for key in keys:
            if key in row:
                bucket.setdefault(key, []).append(row[key])  # type: ignore[union-attr]
    out["by_constraint"] = {
        constraint: {key: round(sum(values) / len(values), 5)
                     for key, values in metrics.items() if values}
        for constraint, metrics in sorted(by_constraint.items())
    }
    return out


def _print_summary(payload: Dict) -> None:
    agreement = payload.get("mask_agreement")
    if agreement:
        print(f"\nmask agreement: IoU mean={agreement.get('iou_mean')} "
              f"median={agreement.get('iou_median')} n={agreement.get('n')}")
    fidelity = payload.get("fidelity")
    if fidelity:
        print(f"fidelity: n={fidelity['n']} "
              f"SSIM_out={fidelity.get('ssim_non_target')} "
              f"SSIM_in={fidelity.get('ssim_in_target')} "
              f"PSNR_out={fidelity.get('psnr_non_target')} "
              f"leak={fidelity.get('leak_out_ratio')}")


__all__ = ["run"]
