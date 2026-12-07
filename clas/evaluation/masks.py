"""Mask agreement: IoU, Dice, precision and recall against a reference mask.

Reported per sample and then aggregated as a mean and a median, because the two
tell different stories: the median describes the *typical* mask while the mean is
pulled down by the difficult tail (low contrast, thin structures, blurry
captures). The paper reports both for exactly that reason.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np


@dataclass
class OverlapScore:
    """Overlap between a constructed mask and a reference mask."""

    iou: float
    dice: float
    precision: float
    recall: float
    predicted_area: int
    reference_area: int
    intersection: int

    def to_dict(self) -> Dict[str, float]:
        return {
            "iou": round(self.iou, 6),
            "dice": round(self.dice, 6),
            "precision": round(self.precision, 6),
            "recall": round(self.recall, 6),
            "predicted_area": self.predicted_area,
            "reference_area": self.reference_area,
            "intersection": self.intersection,
        }


def overlap(predicted: np.ndarray, reference: np.ndarray) -> OverlapScore:
    """IoU / Dice / precision / recall between two boolean masks.

    Both masks must already share a shape; use
    :func:`clas.utils.image.same_size` to align them first. An empty reference
    together with an empty prediction scores 1.0 (perfect agreement); an empty
    prediction against a non-empty reference scores 0.
    """
    predicted = np.asarray(predicted).astype(bool)
    reference = np.asarray(reference).astype(bool)
    if predicted.shape != reference.shape:
        raise ValueError(
            f"Shape mismatch: predicted {predicted.shape} vs reference {reference.shape}"
        )

    intersection = int(np.logical_and(predicted, reference).sum())
    pred_area = int(predicted.sum())
    ref_area = int(reference.sum())
    union = pred_area + ref_area - intersection

    if union == 0:
        iou = dice = precision = recall = 1.0
    else:
        iou = intersection / union
        dice = (2.0 * intersection / (pred_area + ref_area)) if (pred_area + ref_area) else 1.0
        precision = intersection / pred_area if pred_area else 0.0
        recall = intersection / ref_area if ref_area else 0.0

    return OverlapScore(
        iou=iou, dice=dice, precision=precision, recall=recall,
        predicted_area=pred_area, reference_area=ref_area,
        intersection=intersection,
    )


def aggregate(scores: Sequence[OverlapScore]) -> Dict[str, float]:
    """Mean and median of each metric over a split."""
    if not scores:
        return {"n": 0}

    def _stat(values: List[float]) -> tuple[float, float]:
        array = np.asarray(values, dtype=np.float64)
        return float(array.mean()), float(np.median(array))

    out: Dict[str, float] = {"n": len(scores)}
    for name in ("iou", "dice", "precision", "recall"):
        mean, median = _stat([getattr(s, name) for s in scores])
        out[f"{name}_mean"] = round(mean, 6)
        out[f"{name}_median"] = round(median, 6)
    return out


def aggregate_by(scores: Sequence[OverlapScore],
                 groups: Sequence[str]) -> Dict[str, Dict[str, float]]:
    """Aggregate per group label (one label per score)."""
    buckets: Dict[str, List[OverlapScore]] = {}
    for score, group in zip(scores, groups):
        buckets.setdefault(group, []).append(score)
    return {group: aggregate(items) for group, items in sorted(buckets.items())}


__all__ = ["OverlapScore", "overlap", "aggregate", "aggregate_by"]
