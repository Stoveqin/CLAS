"""Screening statistics: pass rates of the five-criterion check.

Produces the numbers behind Table 1 and the per-constraint pass-rate column of
Table 5. Everything is derived from generation records, so it costs no API calls
and can be recomputed at any time.

Two rates are distinguished, and conflating them is a common reporting error:

* **final pass rate** — per category, after the bounded retry;
* **first-round pass rate** — per constraint class, before any retry.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from ..quality.judge import CRITERIA


@dataclass
class PassRate:
    n: int
    passed: int

    @property
    def rate(self) -> float:
        return self.passed / self.n if self.n else float("nan")

    def to_dict(self) -> Dict[str, float]:
        return {"n": self.n, "passed": self.passed,
                "pass_rate": round(self.rate, 4) if self.n else None}


def _pass_of(record: Dict) -> Optional[bool]:
    """Read the pass flag from a record, tolerating both old and new schemas."""
    if "passed" in record:
        return bool(record["passed"])
    judge = record.get("judge") or {}
    if "pass" in judge:
        return bool(judge["pass"])
    return None


def pass_rates(records: Sequence[Dict], group_by: str = "category") -> Dict[str, PassRate]:
    """Pass rate per group (``category``, ``constraint``, ``anomaly_type``, ...)."""
    buckets: Dict[str, PassRate] = defaultdict(lambda: PassRate(0, 0))
    for record in records:
        verdict = _pass_of(record)
        if verdict is None:
            continue
        key = str(record.get(group_by) or "unknown")
        bucket = buckets[key]
        bucket.n += 1
        bucket.passed += int(verdict)
    return dict(sorted(buckets.items()))


def first_round_pass_rates(records: Sequence[Dict],
                           group_by: str = "constraint") -> Dict[str, PassRate]:
    """Pass rate restricted to the first attempt of each sample."""
    first: List[Dict] = []
    for record in records:
        history = (record.get("judge") or {}).get("attempt_history")
        if history:
            first.append({**record, "judge": history[0]})
        else:
            first.append(record)
    return pass_rates(first, group_by)


def criterion_rates(records: Sequence[Dict]) -> Dict[str, float]:
    """Rate at which each of the five criteria was satisfied."""
    counts = {name: 0 for name, _ in CRITERIA}
    total = 0
    for record in records:
        judge = record.get("judge") or {}
        if not any(name in judge for name, _ in CRITERIA):
            continue
        total += 1
        for name, positive in CRITERIA:
            if bool(judge.get(name)) is positive:
                counts[name] += 1
    if total == 0:
        return {}
    return {name: round(value / total, 4) for name, value in counts.items()}


def screening_table(records: Sequence[Dict],
                    group_by: str = "category") -> Dict[str, Dict]:
    """Aggregate pass rates plus per-criterion rates.

    Every :class:`PassRate` is serialised with :meth:`PassRate.to_dict`, so the
    result is directly JSON-serialisable.
    """
    return {
        "group_by": group_by,
        "overall": {name: rate.to_dict()
                    for name, rate in pass_rates(records, "dataset").items()},
        "by_group": {name: rate.to_dict()
                     for name, rate in pass_rates(records, group_by).items()},
        "first_round": {name: rate.to_dict()
                        for name, rate in first_round_pass_rates(records, group_by).items()},
        "criteria": criterion_rates(records),
    }


__all__ = [
    "PassRate",
    "pass_rates",
    "first_round_pass_rates",
    "criterion_rates",
    "screening_table",
]
