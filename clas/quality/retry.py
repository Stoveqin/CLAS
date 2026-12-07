"""The bounded retry loop.

Generation is attempted, judged, and — if it fails — retried, up to
``K = max_regenerations`` extra times (the paper uses ``K = 2``). A sample that
never passes is still returned together with its last verdict, because a
dataset builder usually wants to keep it under a ``failed`` flag rather than
silently drop it; pass ``keep_failures=False`` to discard it instead.

The loop is deliberately kept out of the generator classes so that the same
policy can wrap the normal branch and the anomaly branch, and so that the
ablation arm "no VLM check + retry" is simply ``judge=None``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, TypeVar

from PIL import Image

from ..quality.judge import JudgeVerdict
from ..utils.log import detail, success, warn

T = TypeVar("T")


@dataclass
class RetryOutcome:
    """Result of a bounded retry loop."""

    image: Optional[Image.Image]
    verdict: Optional[JudgeVerdict]
    attempts: int = 0
    passed: bool = False
    #: Per-attempt verdicts, oldest first (one per completed generation).
    history: List[JudgeVerdict] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "attempts": self.attempts,
            "verdict": self.verdict.to_dict() if self.verdict else None,
            "attempt_history": [v.to_dict() for v in self.history],
            "errors": self.errors,
        }


def run_with_retry(
    generate: Callable[[], Optional[Image.Image]],
    judge: Optional[Callable[[Image.Image], JudgeVerdict]] = None,
    *,
    max_attempts: int = 3,
    keep_failures: bool = True,
    label: str = "",
) -> RetryOutcome:
    """Generate, judge, and retry on failure.

    Parameters
    ----------
    generate:
        Zero-argument callable returning a PIL image, or ``None`` on failure.
    judge:
        One-argument callable mapping an image to a :class:`JudgeVerdict`.
        ``None`` disables screening, so exactly one attempt is made.
    max_attempts:
        Total attempts, i.e. ``max_regenerations + 1``.
    keep_failures:
        When False, a run that never passes returns ``image=None``.
    label:
        Prefix for log lines, e.g. ``"breakfast_box/almonds_missing"``.
    """
    if judge is None:
        max_attempts = 1
    max_attempts = max(1, int(max_attempts))

    outcome = RetryOutcome(image=None, verdict=None)
    prefix = f"{label} " if label else ""

    for attempt in range(1, max_attempts + 1):
        image = generate()
        if image is None:
            outcome.errors.append(f"attempt {attempt}: generation returned no image")
            warn(f"{prefix}attempt {attempt}/{max_attempts}: no image")
            continue

        outcome.attempts = attempt
        outcome.image = image

        if judge is None:
            outcome.passed = True
            outcome.verdict = None
            return outcome

        try:
            verdict = judge(image)
        except Exception as exc:  # judge outages must not lose a valid image
            warn(f"{prefix}judge failed ({exc}); accepting image unscreened")
            outcome.passed = True
            outcome.verdict = None
            outcome.errors.append(f"attempt {attempt}: judge error: {exc}")
            return outcome

        outcome.verdict = verdict
        outcome.history.append(verdict)

        if verdict.passed:
            outcome.passed = True
            success(f"{prefix}accepted on attempt {attempt}")
            return outcome

        detail(f"{prefix}attempt {attempt}/{max_attempts} rejected: {verdict.summary()}")
        if attempt == max_attempts:
            break

    if not outcome.passed:
        outcome.passed = False
        if not keep_failures:
            outcome.image = None

    return outcome


__all__ = ["RetryOutcome", "run_with_retry"]
