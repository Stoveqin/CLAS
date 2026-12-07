"""Paired significance tests for ablation arms.

The ablation compares arms on the *same* matched cases, so the tests must be
paired:

* **Wilcoxon signed-rank** for continuous metrics (PSNR, leakage, SSIM). It makes
  no normality assumption, which matters because leakage distributions are
  heavily skewed;
* **McNemar / exact binomial** for the pass rates, which are paired binary
  outcomes;
* **bootstrap** confidence intervals for effect sizes, because a bare p-value
  says nothing about how large the effect is.

SSIM is deliberately *not* the headline metric: in the paper's ablation it is
not significant while PSNR and leakage are, and reporting only SSIM would be
unreproducible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np


@dataclass
class PairedResult:
    metric: str
    n: int
    mean_a: float
    mean_b: float
    delta: float
    p_value: float
    direction_better: Optional[str] = None
    ci_low: Optional[float] = None
    ci_high: Optional[float] = None

    @property
    def significant(self) -> bool:
        return self.p_value < 0.05

    def to_dict(self) -> Dict[str, object]:
        return {
            "metric": self.metric,
            "n": self.n,
            "mean_a": round(self.mean_a, 5),
            "mean_b": round(self.mean_b, 5),
            "delta": round(self.delta, 5),
            "p_value": round(self.p_value, 6),
            "significant": self.significant,
            "ci_low": None if self.ci_low is None else round(self.ci_low, 5),
            "ci_high": None if self.ci_high is None else round(self.ci_high, 5),
        }


def paired_wilcoxon(values_a: Sequence[float], values_b: Sequence[float],
                    metric: str = "", n_bootstrap: int = 2000,
                    seed: int = 0) -> PairedResult:
    """Wilcoxon signed-rank test with a bootstrap CI on the mean difference."""
    from scipy import stats

    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if len(a) < 5:
        return PairedResult(metric, len(a), float("nan"), float("nan"),
                            float("nan"), float("nan"))

    try:
        p_value = float(stats.wilcoxon(a, b).pvalue)
    except ValueError:
        p_value = 1.0

    differences = b - a
    rng = np.random.default_rng(seed)
    boot = [float(np.mean(rng.choice(differences, size=len(differences), replace=True)))
            for _ in range(n_bootstrap)]
    ci_low, ci_high = np.percentile(boot, [2.5, 97.5])

    return PairedResult(
        metric=metric, n=int(len(a)),
        mean_a=float(a.mean()), mean_b=float(b.mean()),
        delta=float(b.mean() - a.mean()), p_value=p_value,
        ci_low=float(ci_low), ci_high=float(ci_high),
    )


@dataclass
class PairedBinaryResult:
    metric: str
    n: int
    both_pass: int
    a_only: int
    b_only: int
    both_fail: int
    p_value: float

    @property
    def significant(self) -> bool:
        return self.p_value < 0.05

    def to_dict(self) -> Dict[str, object]:
        return {
            "metric": self.metric,
            "n": self.n,
            "both_pass": self.both_pass,
            "a_only": self.a_only,
            "b_only": self.b_only,
            "both_fail": self.both_fail,
            "p_value": round(self.p_value, 6),
            "significant": self.significant,
        }


def paired_binary(passes_a: Sequence[bool], passes_b: Sequence[bool],
                  metric: str = "pass_rate") -> PairedBinaryResult:
    """Exact McNemar test on paired binary outcomes."""
    from scipy import stats

    both_pass = a_only = b_only = both_fail = 0
    for a, b in zip(passes_a, passes_b):
        if a and b:
            both_pass += 1
        elif a and not b:
            a_only += 1
        elif b and not a:
            b_only += 1
        else:
            both_fail += 1

    discordant = a_only + b_only
    if discordant == 0:
        p_value = 1.0
    else:
        p_value = float(stats.binomtest(b_only, discordant, 0.5).pvalue)

    return PairedBinaryResult(metric, both_pass + a_only + b_only + both_fail,
                              both_pass, a_only, b_only, both_fail, p_value)


def win_rate(values_a: Sequence[float], values_b: Sequence[float],
             higher_is_better: bool = True) -> float:
    """Fraction of paired cases where arm B is strictly better than arm A."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if len(a) == 0:
        return float("nan")
    better = (b > a) if higher_is_better else (b < a)
    return float(better.mean())


def summarise(values: Sequence[float]) -> Dict[str, float]:
    """Mean, median and standard deviation, ignoring NaNs."""
    array = np.asarray([v for v in values if v is not None and np.isfinite(v)],
                       dtype=np.float64)
    if len(array) == 0:
        return {"n": 0}
    return {
        "n": int(len(array)),
        "mean": round(float(array.mean()), 5),
        "median": round(float(np.median(array)), 5),
        "std": round(float(array.std(ddof=0)), 5),
    }


def compare_arms(cases_a: Dict[str, Dict], cases_b: Dict[str, Dict],
                 metrics: Sequence[str],
                 higher_is_better: Dict[str, bool]) -> List[Dict[str, object]]:
    """Paired comparison of two arm tables keyed by case id."""
    shared = sorted(set(cases_a) & set(cases_b))
    rows: List[Dict[str, object]] = []
    for metric in metrics:
        a_values = [cases_a[c].get(metric) for c in shared]
        b_values = [cases_b[c].get(metric) for c in shared]
        result = paired_wilcoxon(a_values, b_values, metric=metric)
        row = result.to_dict()
        row["win_rate_b_better"] = round(
            win_rate(a_values, b_values, higher_is_better.get(metric, True)), 4
        )
        rows.append(row)
    return rows


__all__ = [
    "PairedResult",
    "PairedBinaryResult",
    "paired_wilcoxon",
    "paired_binary",
    "win_rate",
    "summarise",
    "compare_arms",
]
