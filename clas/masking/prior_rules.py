"""Scene-prior rules for breakfast_box and splicing_connectors (strategy SRS).

These are the two categories where a text prompt cannot express the region the
annotation should cover:

* **breakfast_box** — a compartment is a container, so a "proportion" anomaly
  must cover a whole compartment rather than the pixels whose colour moved; a
  "fruit replaced" anomaly must cover the fruit compartment including the new
  fruit; an "extra object" anomaly must cover exactly the object that should not
  be there.
* **splicing_connectors** — a cable is a thin structure that SAM 3 segments
  poorly once it is broken or re-routed, and the two connectors form a symmetric
  pair, so the affected end has to be identified by area comparison rather than
  by segmentation.

Each function takes a :class:`~clas.masking.strategies.StrategyContext`, so the
SAM 3 backend, thresholds and caches come in as configuration and the rule
itself stays pure geometry.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from PIL import Image

from ..utils.image import same_size
from .postprocess import bbox, bbox_fill, clean, close, convex_hull_fill
from .strategies import StrategyContext


# ---------------------------------------------------------------------------
# breakfast_box
# ---------------------------------------------------------------------------
def compartment_mask(ctx: StrategyContext, side: str,
                     prompts: Optional[Sequence[str]] = None) -> np.ndarray:
    """Segment one compartment of the breakfast box and fill it solid.

    The compartment is a container: its interior is filled so that the fruit or
    cereal sitting in it is covered as well, which is what the annotation rules
    in the paper ask for ("all possible positions of the ingredient").
    """
    prompts = prompts or (f"{side} compartment",)
    width, height = ctx.size
    best = np.zeros((height, width), dtype=bool)
    best_area = 0
    for prompt in prompts:
        mask = same_size(ctx.segmenter.union(ctx.generated, prompt), width, height)
        area = int(mask.sum())
        if area > best_area:
            best, best_area = mask, area
    if best_area == 0:
        return best
    return convex_hull_fill(best, erode_kernel=11)


def compartment_ratio(ctx: StrategyContext,
                      threshold: float = 12.0) -> np.ndarray:
    """Proportion anomaly: label the compartment(s) whose content changed most.

    A proportion error is a relative quantity error, so the annotation covers
    the compartment that lost or gained material. When neither compartment
    exceeds ``threshold`` in mean absolute difference, the more-changed one is
    labelled anyway, so the mask is never empty.
    """
    width, height = ctx.size
    normal_np = np.asarray(ctx.normal.convert("RGB").resize((width, height), Image.BICUBIC))
    gen_np = np.asarray(ctx.generated.convert("RGB"))
    diff = np.abs(normal_np.astype(np.int16) - gen_np.astype(np.int16)).mean(axis=2)

    left = compartment_mask(ctx, "left")
    right = compartment_mask(ctx, "right")

    def mean_diff(region: np.ndarray) -> float:
        return float(diff[region].mean()) if region.any() else 0.0

    left_score, right_score = mean_diff(left), mean_diff(right)
    final = np.zeros((height, width), dtype=bool)
    if left_score >= threshold:
        final |= left
    if right_score >= threshold:
        final |= right
    if not final.any():
        final |= left if left_score >= right_score else right
    return final


def compartment_solid(ctx: StrategyContext, side: str = "left") -> np.ndarray:
    """Anchor for replacement anomalies: the compartment holding the object."""
    return compartment_mask(ctx, side)


def extra_object(ctx: StrategyContext,
                 prompts: Optional[Sequence[str]] = None) -> np.ndarray:
    """Extra-object anomaly: segment the intruding object on the edited image.

    The intruder is scene-dependent and unbounded, so a small vocabulary of
    plausible intruders is tried and the union is returned. An empty result means
    SAM 3 found nothing, which the caller can detect and fall back on.
    """
    prompts = prompts or (
        "block", "toy", "key", "clip", "figurine",
        "small object", "extra object",
    )
    width, height = ctx.size
    final = np.zeros((height, width), dtype=bool)
    for prompt in prompts:
        final |= same_size(ctx.segmenter.union(ctx.generated, prompt), width, height)
    return ctx.clean(final)


# ---------------------------------------------------------------------------
# splicing_connectors
# ---------------------------------------------------------------------------
def cable_break(ctx: StrategyContext,
                threshold: float = 25.0) -> np.ndarray:
    """Disconnected cable: the missing segment inside the original cable region.

    Segmenting a broken cable is unreliable, so the change is measured inside the
    cable region of the *normal* image, where the geometry is known.
    """
    import cv2

    width, height = ctx.size
    cable_n = same_size(ctx.segmenter.union(ctx.normal, "cable"), width, height)
    if not cable_n.any():
        return np.zeros((height, width), dtype=bool)

    normal_np = np.asarray(ctx.normal.convert("RGB").resize((width, height), Image.BICUBIC))
    gen_np = np.asarray(ctx.generated.convert("RGB"))
    diff = np.abs(normal_np.astype(np.int16) - gen_np.astype(np.int16)).mean(axis=2)

    raw = ((diff > threshold) & cable_n).astype(np.uint8) * 255
    raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return clean(raw > 127, opening_kernel=0, min_area=50)


def between_connectors(ctx: StrategyContext) -> np.ndarray:
    """Rectangle between the two connectors (cable-count decrease)."""
    width, height = ctx.size
    left = same_size(ctx.segmenter.union(ctx.generated, "left connector"), width, height)
    right = same_size(ctx.segmenter.union(ctx.generated, "right connector"), width, height)
    if not left.any() or not right.any():
        cable = same_size(ctx.segmenter.union(ctx.generated, "cable"), width, height)
        return bbox_fill(cable)

    left_box, right_box = bbox(left), bbox(right)
    if left_box is None or right_box is None:
        return np.zeros((height, width), dtype=bool)

    x1 = left_box[2]          # right edge of the left connector
    x2 = right_box[0]         # left edge of the right connector
    y1 = min(left_box[1], right_box[1])
    y2 = max(left_box[3], right_box[3])
    out = np.zeros((height, width), dtype=bool)
    if x1 < x2:
        out[y1:y2, x1:x2] = True
    return out


def whole_assembly(ctx: StrategyContext, pad: int = 10) -> np.ndarray:
    """Bounding box of cables and connectors (cable-too-short)."""
    width, height = ctx.size
    mask = np.zeros((height, width), dtype=bool)
    for prompt in ("cable", "left connector", "right connector"):
        mask |= same_size(ctx.segmenter.union(ctx.generated, prompt), width, height)
    if not mask.any():
        return mask
    return bbox_fill(mask, pad=pad)


def connector_asymmetry(ctx: StrategyContext,
                        ratio_tolerance: float = 1.2) -> np.ndarray:
    """Asymmetric connectors: label the side whose area deviates.

    If one side vanished entirely, the remaining side is labelled (it is the side
    whose count changed); if both sides are within ``ratio_tolerance`` the pair is
    labelled together, because the asymmetry is then a genuine pair-level error.
    """
    width, height = ctx.size
    left = same_size(ctx.segmenter.union(ctx.generated, "left connector"), width, height)
    right = same_size(ctx.segmenter.union(ctx.generated, "right connector"), width, height)
    left_area, right_area = int(left.sum()), int(right.sum())
    if left_area == 0 and right_area == 0:
        return np.zeros((height, width), dtype=bool)
    if left_area == 0:
        return convex_hull_fill(right)
    if right_area == 0:
        return convex_hull_fill(left)

    ratio = max(left_area, right_area) / min(left_area, right_area)
    if ratio < ratio_tolerance:
        return convex_hull_fill(close(left | right, kernel=15))
    bigger = left if left_area > right_area else right
    return convex_hull_fill(bigger)


def connector_missing(ctx: StrategyContext,
                      vanish_ratio: float = 0.3) -> np.ndarray:
    """Missing connector: the position it occupied in the source normal image."""
    width, height = ctx.size
    pairs = (("left connector", "left"), ("right connector", "right"))
    final = np.zeros((height, width), dtype=bool)
    for prompt, _side in pairs:
        before = same_size(ctx.segmenter.union(ctx.normal, prompt), width, height)
        after = same_size(ctx.segmenter.union(ctx.generated, prompt), width, height)
        if before.any() and int(after.sum()) < vanish_ratio * int(before.sum()):
            final |= before
    return convex_hull_fill(close(final, kernel=15)) if final.any() else final


def connector_area_selected(ctx: StrategyContext,
                            prompts: Sequence[str] = ("left connector",
                                                      "right connector")) -> np.ndarray:
    """Extra connectors: mark the connector instances present in the edit."""
    width, height = ctx.size
    final = np.zeros((height, width), dtype=bool)
    for prompt in prompts:
        final |= same_size(ctx.segmenter.union(ctx.generated, prompt), width, height)
    return ctx.clean(final)


def cookies_relation(ctx: StrategyContext,
                     prompts: Sequence[str] = ("cookie", "black cookie",
                                               "dark cookie", "yellow cookie")) -> np.ndarray:
    """Cookies relation anomaly: label every cookie on the edited image.

    A colour-to-plate pairing error moves no object and changes no count, so the
    change hint is weak and instance selection would keep only the cookie that
    happens to have moved. The pairing is a scene-level relation, so the
    annotation covers all cookies: any of them may be the one on the wrong plate.
    """
    width, height = ctx.size
    final = np.zeros((height, width), dtype=bool)
    for prompt in prompts:
        final |= same_size(ctx.segmenter.union(ctx.generated, prompt), width, height)
    return ctx.clean(final) if final.any() else final


__all__ = [
    "compartment_mask",
    "compartment_ratio",
    "compartment_solid",
    "extra_object",
    "cable_break",
    "between_connectors",
    "whole_assembly",
    "connector_asymmetry",
    "connector_missing",
    "connector_area_selected",
    "cookies_relation",
]
