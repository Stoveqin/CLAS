"""Compare ablation arms and write the paper's tables.

Given ``records/{full,noneg,noqc}.jsonl`` plus the metrics computed on each arm's
output images, this produces:

* the quality / fidelity table with paired Wilcoxon tests;
* the pass-rate table with an exact McNemar test;
* the cost table (per-case seconds, attempts, and the per-valid-image cost).

Usage::

    python tools/ablation_report.py --root outputs/ablation --out ABLATION.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from clas.evaluation.stats import (  # noqa: E402
    paired_binary,
    paired_wilcoxon,
    summarise,
    win_rate,
)
from clas.utils.io import load_jsonl, write_json  # noqa: E402
from clas.utils.log import info, warn  # noqa: E402

ARM_LABELS = {
    "full": "CLAS (full)",
    "noneg": "w/o negative constraints",
    "noqc": "w/o VLM check + retry",
}

#: metric -> whether a larger value is better
METRICS = {
    "psnr_non_target": True,
    "ssim_non_target": True,
    "ssim_full": True,
    "leak_out_ratio": False,
    "change_in_target": True,
    "border_ratio": False,
    "spread": False,
}


def _fmt(value: Optional[float], digits: int = 4) -> str:
    if value is None:
        return "—"
    try:
        if value != value:
            return "—"
    except TypeError:
        return str(value)
    return f"{value:.{digits}f}"


def load_arm(path: Path) -> Dict[str, Dict]:
    """Load one arm keyed by case id, keeping only saved samples."""
    rows = {}
    for record in load_jsonl(path):
        if not record.get("saved", True):
            continue
        rows[record["case_id"]] = record
    return rows


def quality_table(arms: Dict[str, Dict[str, Dict]],
                  metrics: Optional[Dict[str, Dict]] = None) -> List[str]:
    """Mean metric per arm, plus the paired test against the full arm."""
    lines = ["| arm | N | pass rate | " + " | ".join(METRICS) + " |",
             "|---|---|" + "---|" * (len(METRICS) + 1)]
    for arm, records in arms.items():
        values = [record.get("passed") for record in records.values()]
        mean_pass = (sum(1 for v in values if v) / len(values)) if values else None
        cells = []
        for metric in METRICS:
            if metrics and arm in metrics:
                series = [row.get(metric) for row in metrics[arm].values()]
            else:
                series = [record.get(metric) for record in records.values()]
            cells.append(_fmt(summarise(series).get("mean")))
        lines.append(f"| {ARM_LABELS.get(arm, arm)} | {len(records)} | "
                     f"{_fmt(mean_pass)} | " + " | ".join(cells) + " |")
    return lines


def paired_table(arms: Dict[str, Dict[str, Dict]],
                 metrics: Optional[Dict[str, Dict]] = None) -> List[str]:
    """Paired comparisons of each ablated arm against the full one."""
    if "full" not in arms:
        return ["_the full arm is missing; cannot run paired tests_", ""]

    lines = ["| comparison | metric | full | ablated | delta | Wilcoxon p | better cases |",
             "|---|---|---|---|---|---|---|"]
    for arm, records in arms.items():
        if arm == "full":
            continue
        for metric, higher_better in METRICS.items():
            a, b = [], []
            for case_id in sorted(set(arms["full"]) & set(records)):
                first = _lookup(metrics, "full", case_id, metric, arms["full"][case_id])
                second = _lookup(metrics, arm, case_id, metric, records[case_id])
                if first is None or second is None:
                    continue
                a.append(first)
                b.append(second)
            if len(a) < 5:
                continue
            result = paired_wilcoxon(a, b, metric=metric)
            rate = win_rate(a, b, higher_is_better)
            lines.append(
                f"| {ARM_LABELS.get(arm, arm)} | {metric} | "
                f"{_fmt(result.mean_a)} | {_fmt(result.mean_b)} | "
                f"{_fmt(result.delta)} | {_fmt(result.p_value)} | "
                f"{_fmt(rate, 3)} |"
            )

    lines += ["", "| comparison | pass rate (full / ablated) | discordant pairs | McNemar p |",
              "|---|---|---|---|"]
    full_ids = set(arms["full"])
    for arm, records in arms.items():
        if arm == "full":
            continue
        shared = sorted(full_ids & set(records))
        if len(shared) < 5:
            continue
        passes_full = [bool(arms["full"][case_id].get("passed")) for case_id in shared]
        passes_arm = [bool(records[case_id].get("passed")) for case_id in shared]
        result = paired_binary(passes_full, passes_arm)
        lines.append(
            f"| {ARM_LABELS.get(arm, arm)} | "
            f"{sum(passes_full)} / {sum(passes_arm)} | "
            f"+{result.b_only}/-{result.a_only} | {_fmt(result.p_value)} |"
        )
    return lines


def cost_table(arms: Dict[str, Dict[str, Dict]]) -> List[str]:
    """Wall-clock cost per arm, with the per-valid-image cost."""
    lines = ["| arm | cases | attempts | accepted | median (s) | total (s) | per valid (s) |",
             "|---|---|---|---|---|---|---|"]
    for arm, records in arms.items():
        times = [record.get("t_case_s") for record in records.values()
                 if record.get("t_case_s") is not None]
        attempts = [record.get("n_attempts", 1) for record in records.values()]
        accepted = sum(1 for record in records.values() if record.get("passed"))
        total = sum(times) if times else 0.0
        times_sorted = sorted(times)
        median = times_sorted[len(times_sorted) // 2] if times_sorted else None
        per_valid = (total / accepted) if accepted else None
        lines.append(
            f"| {ARM_LABELS.get(arm, arm)} | {len(records)} | "
            f"{sum(attempts)} | {accepted} | {_fmt(median, 1)} | "
            f"{_fmt(total, 1)} | {_fmt(per_valid, 1)} |"
        )
    return lines


def _lookup(metrics, arm, case_id, metric, record):
    if metrics and arm in metrics:
        row = metrics[arm].get(case_id)
        if row is not None:
            return row.get(metric)
    return record.get(metric)


def build_report(arms: Dict[str, Dict[str, Dict]],
                 metrics: Optional[Dict[str, Dict]] = None,
                 title: str = "Ablation") -> str:
    parts = [
        f"# {title}", "",
        "All arms share the same matched cases, so every comparison is paired.", "",
        "## 1 Generation quality and constraint fidelity", "",
        *quality_table(arms, metrics), "",
        "## 2 Paired significance tests", "",
        *paired_table(arms, metrics), "",
        "## 3 Cost", "",
        *cost_table(arms), "",
    ]
    return "\n".join(parts) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="outputs/ablation",
                        help="directory holding records/{arm}.jsonl")
    parser.add_argument("--metrics", default=None,
                        help="optional JSON: {arm: {case_id: {metric: value}}}")
    parser.add_argument("--out", default="ABLATION.md")
    parser.add_argument("--title", default="CLAS ablation")
    args = parser.parse_args()

    records_dir = Path(args.root) / "records"
    arms: Dict[str, Dict] = {}
    for arm in ("full", "noneg", "noqc"):
        path = records_dir / f"{arm}.jsonl"
        if not path.exists():
            warn(f"missing arm records: {path}")
            continue
        arms[arm] = load_arm(path)
    if not arms:
        warn("no arm records found")
        return 1
    info(f"arms: { {arm: len(rows) for arm, rows in arms.items()} }")

    metrics = None
    if args.metrics and Path(args.metrics).exists():
        import json

        metrics = json.loads(Path(args.metrics).read_text(encoding="utf-8"))

    report = build_report(arms, metrics, args.title)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    info(f"wrote {out}")
    write_json(out.with_suffix(".json"),
               {arm: len(rows) for arm, rows in arms.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
