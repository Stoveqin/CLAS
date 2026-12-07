"""``clas report`` -- render markdown tables straight from generation records.

This is the "no API calls" path: everything is derived from the JSONL records
written by ``clas gen`` (optionally enriched by ``clas eval``). It produces the
screening table (Table 1), the per-constraint pass-rate and fidelity table
(Table 5) and a dataset-scale table.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

from ..evaluation.screening import criterion_rates, first_round_pass_rates, pass_rates
from ..utils.io import load_jsonl, write_json
from ..utils.log import info, section, warn


def _fmt(value, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        if value != value:  # NaN
            return "—"
        return f"{value:.{digits}f}"
    return str(value)


def _load(paths: Sequence[str]) -> List[Dict]:
    rows: List[Dict] = []
    for path in paths:
        if not Path(path).exists():
            warn(f"missing records file: {path}")
            continue
        rows.extend(load_jsonl(path))
    return rows


def screening_table(records: Sequence[Dict], group_by: str = "category") -> List[str]:
    """Pass rate per group, with the five per-criterion rates alongside."""
    rates = pass_rates(records, group_by)
    if not rates:
        return ["_no records with a judge verdict_", ""]

    criteria = criterion_rates(records)
    header = (f"| {group_by} | N | pass rate | target present | change visible | "
              f"non-target kept | right object | no extra change |")
    lines = [header, "|---" * 7 + "|"]
    for name, rate in rates.items():
        lines.append(
            f"| {name} | {rate.n} | {_fmt(rate.rate)} | "
            f"{_fmt(criteria.get('target_anomaly_present'))} | "
            f"{_fmt(criteria.get('change_visible'))} | "
            f"{_fmt(criteria.get('non_target_parts_preserved'))} | "
            f"{_fmt(criteria.get('wrong_object_changed'))} | "
            f"{_fmt(criteria.get('extra_unrelated_change'))} |"
        )

    total = sum(rate.n for rate in rates.values())
    passed = sum(rate.passed for rate in rates.values())
    lines.append(f"| **average** | {total} | {_fmt(passed / total if total else None)} | "
                 + " | ".join(f"{_fmt(criteria.get(k))}" for k in (
                     "target_anomaly_present", "change_visible",
                     "non_target_parts_preserved", "wrong_object_changed",
                     "extra_unrelated_change")) + " |")
    return lines


def first_round_table(records: Sequence[Dict]) -> List[str]:
    """First-round (pre-retry) pass rate per constraint family."""
    rates = first_round_pass_rates(records, "constraint")
    if not rates:
        return ["_no constraint labels in the records_", ""]
    lines = ["| constraint | N | first-round pass rate |", "|---|---|---|"]
    for name, rate in rates.items():
        if name in ("None", "unknown"):
            continue
        lines.append(f"| {name} | {rate.n} | {_fmt(rate.rate)} |")
    return lines


def retry_table(records: Sequence[Dict]) -> List[str]:
    """How many attempts were needed, and how often the retry rescued a sample."""
    attempts: Dict[int, int] = defaultdict(int)
    rescued = 0
    total = 0
    for record in records:
        count = int(record.get("attempts") or 1)
        attempts[count] += 1
        total += 1
        if record.get("passed") and count > 1:
            rescued += 1
    if not total:
        return ["_no records_", ""]
    lines = ["| attempts | samples | share |", "|---|---|---|"]
    for count in sorted(attempts):
        lines.append(f"| {count} | {attempts[count]} | {_fmt(attempts[count] / total)} |")
    lines.append(f"\nRescued by retry: **{rescued}** of {total} "
                 f"({_fmt(rescued / total)}).")
    return lines


def dataset_table(records: Sequence[Dict]) -> List[str]:
    """How many samples per dataset / scene / anomaly type."""
    by_dataset: Dict[str, int] = defaultdict(int)
    by_scene: Dict[str, int] = defaultdict(int)
    by_constraint: Dict[str, int] = defaultdict(int)
    for record in records:
        by_dataset[str(record.get("dataset") or "unknown")] += 1
        by_scene[str(record.get("scene") or "unknown")] += 1
        by_constraint[str(record.get("constraint") or "unmapped")] += 1

    lines = ["| dataset | samples |", "|---|---|"]
    for name, count in sorted(by_dataset.items()):
        lines.append(f"| {name} | {count} |")
    lines += ["", "| constraint | samples |", "|---|---|"]
    for name, count in sorted(by_constraint.items(), key=lambda kv: -kv[1]):
        lines.append(f"| {name} | {count} |")
    return lines


def build_report(records: Sequence[Dict], title: str = "CLAS results") -> str:
    """Assemble the full markdown report."""
    parts = [
        f"# {title}", "",
        f"Generated from {len(records)} records.", "",
        "## 1 Screening pass rate (Qwen-VL-Max, five criteria)", "",
        *screening_table(records, "category"), "",
        "### Per dataset", "",
        *screening_table(records, "dataset"), "",
        "## 2 First-round pass rate per constraint family", "",
        *first_round_table(records), "",
        "## 3 Bounded retry", "",
        *retry_table(records), "",
        "## 4 Dataset scale", "",
        *dataset_table(records), "",
    ]
    return "\n".join(parts) + "\n"


def run(args: argparse.Namespace) -> int:
    section("report")
    records = _load([p for p in args.records.split(",") if p.strip()])
    if not records:
        warn("no records loaded; nothing to report")
        return 1
    info(f"{len(records)} record(s)")

    markdown = build_report(records, title=args.title)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(markdown, encoding="utf-8")
    info(f"wrote {out}")

    summary = {
        "n_records": len(records),
        "by_dataset": {k: v.to_dict() for k, v in pass_rates(records, "dataset").items()},
        "by_category": {k: v.to_dict() for k, v in pass_rates(records, "category").items()},
        "by_constraint": {k: v.to_dict() for k, v in pass_rates(records, "constraint").items()},
    }
    write_json(out.with_suffix(".json"), summary)
    return 0


__all__ = [
    "screening_table",
    "first_round_table",
    "retry_table",
    "dataset_table",
    "build_report",
    "run",
]
