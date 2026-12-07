"""The four mask-construction strategies.

The paper names them SRS, SDS, PUS and CIS:

===========  ================================================================
Strategy     Rule
===========  ================================================================
SDS          ``Clean(Phi_norm XOR Phi_gen)`` -- quantity, colour and liquid-level
             changes are exactly the part present in one image and not the other
             (Eq. 5).
PUS          ``Phi_norm U Phi_gen`` -- a displacement has two ends, so both the
             origin and the destination must be labelled (Eq. 6).
CIS          Keep the SAM 3 instances whose overlap with the change hint exceeds
             ``delta`` (Eq. 12) -- used when segmentation alone is unreliable
             (VID-AD low-light / blurry / mesh).
SRS          A scene-specific structural prior replaces segmentation: pushpins
             grid cells and the screw-bag "bag minus parts" rule (Eq. 4).
===========  ================================================================

``Phi(I, T)`` is the union over prompts of the union over instances returned for
that prompt (Eq. 3).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

import numpy as np
from PIL import Image

from ..utils.image import same_size, union as union_masks
from .backends import Segmenter
from .change_hint import ChangeHintConfig, change_hint, overlap_ratio
from .postprocess import (
    centroid,
    clean,
    convex_hull_fill,
    crop_right,
    dilate,
    keep_largest_components,
    solid_fill,
)

STRATEGY_NAMES = ("SRS", "SDS", "PUS", "CIS")


@dataclass
class StrategyContext:
    """Everything a strategy needs for one sample."""

    normal: Image.Image
    generated: Image.Image
    prompts: Sequence[str]
    segmenter: Segmenter
    opening_kernel: int = 7
    min_area: int = 50
    part_dilation: int = 9
    hint_overlap: float = 0.7
    hint_config: Optional[ChangeHintConfig] = None
    #: Optional per-image union cache, keyed on prompt.
    cache: dict = field(default_factory=dict)

    @property
    def size(self) -> tuple[int, int]:
        return self.generated.width, self.generated.height

    def phi(self, image: Image.Image, prompts: Optional[Sequence[str]] = None,
            cache_key: Optional[str] = None) -> np.ndarray:
        """Segmentation union ``Phi(I, T)`` for one image (Eq. 3)."""
        prompts = list(prompts if prompts is not None else self.prompts)
        width, height = image.size
        masks: List[np.ndarray] = []
        for prompt in prompts:
            key = (cache_key, prompt) if cache_key else None
            if key is not None and key in self.cache:
                masks.append(self.cache[key])
                continue
            mask = same_size(self.segmenter.union(image, prompt), width, height)
            if key is not None:
                self.cache[key] = mask
            masks.append(mask)
        if not masks:
            return np.zeros((height, width), dtype=bool)
        return union_masks(masks, shape=(height, width))

    def instances(self, image: Image.Image, prompt: str) -> List[np.ndarray]:
        width, height = image.size
        return [same_size(m, width, height)
                for m in self.segmenter.instances(image, prompt)]

    def clean(self, mask: np.ndarray) -> np.ndarray:
        return clean(mask, opening_kernel=self.opening_kernel, min_area=self.min_area)


# ---------------------------------------------------------------------------
# SDS -- symmetric difference
# ---------------------------------------------------------------------------
def symmetric_difference(ctx: StrategyContext) -> np.ndarray:
    """``Clean(Phi_norm XOR Phi_gen)`` (Eq. 5)."""
    width, height = ctx.size
    normal_mask = same_size(ctx.phi(ctx.normal, cache_key="normal"), width, height)
    generated_mask = same_size(ctx.phi(ctx.generated), width, height)
    return ctx.clean(np.logical_xor(normal_mask, generated_mask))


# ---------------------------------------------------------------------------
# PUS -- position union
# ---------------------------------------------------------------------------
def position_union(ctx: StrategyContext) -> np.ndarray:
    """``Phi_norm U Phi_gen`` (Eq. 6)."""
    width, height = ctx.size
    normal_mask = same_size(ctx.phi(ctx.normal, cache_key="normal"), width, height)
    generated_mask = same_size(ctx.phi(ctx.generated), width, height)
    return ctx.clean(normal_mask | generated_mask)


# ---------------------------------------------------------------------------
# CIS -- change-hint instance selection
# ---------------------------------------------------------------------------
def instance_selection(ctx: StrategyContext, *, fallback: bool = True) -> np.ndarray:
    """Keep instances overlapping the change hint by more than ``delta``.

    When nothing survives, fall back to the largest clean change-hint component
    rather than returning an empty mask; an empty mask would silently poison the
    training set that later consumes it.
    """
    width, height = ctx.size
    hint = change_hint(ctx.normal, ctx.generated,
                       ctx.hint_config or ChangeHintConfig(min_area=ctx.min_area))

    candidates = []
    for prompt in ctx.prompts:
        for instance in ctx.instances(ctx.generated, prompt):
            if int(instance.sum()) == 0:
                continue
            ratio = overlap_ratio(instance, hint)
            if ratio <= ctx.hint_overlap:
                continue
            candidates.append((ratio, instance))

    final = np.zeros((height, width), dtype=bool)
    if candidates:
        candidates.sort(key=lambda pair: pair[0], reverse=True)
        for _, instance in candidates:
            final |= instance
        return ctx.clean(final)

    if not fallback:
        return final
    return ctx.clean(keep_largest_components(hint, max_components=1))


# ---------------------------------------------------------------------------
# SRS -- scene-prior rules
# ---------------------------------------------------------------------------
def bag_minus_parts(ctx: StrategyContext, bag_prompts: Sequence[str],
                    part_prompts: Sequence[str],
                    drop_ratio: float = 0.85) -> np.ndarray:
    """``Fill(B k) \\ U Dilate(P kj, kd)`` (Eq. 4).

    The region of a decrease-type bag anomaly is the filled bag interior with all
    surviving parts removed and dilated to cover their attachment areas. The
    hull is applied to the *bag* rather than to the result: filling after the
    subtraction would paint the parts straight back in, which is the opposite of
    what the annotation should express.

    The right-hand seal strip is cropped away because it is always present and
    never part of the anomaly.
    """
    width, height = ctx.size
    bag = np.zeros((height, width), dtype=bool)
    for prompt in bag_prompts:
        bag |= same_size(ctx.segmenter.union(ctx.generated, prompt), width, height)
    if not bag.any():
        return np.zeros((height, width), dtype=bool)

    bag = keep_largest_components(bag, max_components=1)
    bag = crop_right(bag, keep_ratio=drop_ratio)
    bag = convex_hull_fill(bag)

    parts = np.zeros((height, width), dtype=bool)
    for prompt in part_prompts:
        parts |= same_size(ctx.segmenter.union(ctx.generated, prompt), width, height)
    parts = dilate(parts, kernel=ctx.part_dilation)

    return bag & ~parts


def grid_cells(ctx: StrategyContext, prompt: str) -> List[np.ndarray]:
    """Sort divider-cell instances into reading order (row-major)."""
    return sort_cells(ctx.instances(ctx.generated, prompt),
                      rows=3, cols=5)


def sort_cells(cells: Sequence[np.ndarray], rows: int, cols: int) -> List[np.ndarray]:
    """Order cell masks row-major without relying on a detector's output order."""
    items = []
    for cell in cells:
        centre = centroid(cell)
        if centre is not None:
            items.append((centre, cell))
    if not items:
        return []
    items.sort(key=lambda pair: pair[0][1])
    per_row = max(1, round(len(items) / max(rows, 1)))
    ordered: List[np.ndarray] = []
    for start in range(0, len(items), per_row):
        group = items[start:start + per_row]
        group.sort(key=lambda pair: pair[0][0])
        ordered.extend(cell for _, cell in group)
    return ordered


def assign_to_cells(cells: Sequence[np.ndarray], items: Sequence[np.ndarray],
                    min_share: float = 0.3) -> dict[int, List[np.ndarray]]:
    """Assign each item to the cell holding most of its area."""
    buckets: dict[int, List[np.ndarray]] = {i: [] for i in range(len(cells))}
    for item in items:
        best_index, best_overlap = -1, 0
        for index, cell in enumerate(cells):
            aligned = same_size(item, cell.shape[1], cell.shape[0])
            overlap = int(np.logical_and(cell, aligned).sum())
            if overlap > best_overlap:
                best_overlap, best_index = overlap, index
        if best_index >= 0 and best_overlap >= min_share * max(1, int(item.sum())):
            buckets[best_index].append(item)
    return buckets


def pushpins_count_mask(ctx: StrategyContext, *, increase: bool,
                        cell_prompt: str = "black_divider",
                        pin_prompt: str = "pushpins",
                        rows: int = 3, cols: int = 5,
                        min_share: float = 0.3) -> np.ndarray:
    """Pushpins count anomaly (SRS).

    Decrease: label the whole cell plus its pins, filled solid.
    Increase: label only the pin instances that appeared in that cell.
    """
    width, height = ctx.size
    cells_n = sort_cells(ctx.instances(ctx.normal, cell_prompt), rows, cols)
    cells_g = sort_cells(ctx.instances(ctx.generated, cell_prompt), rows, cols)
    pins_n = ctx.instances(ctx.normal, pin_prompt)
    pins_g = ctx.instances(ctx.generated, pin_prompt)

    bucket_n = assign_to_cells(cells_n, pins_n, min_share)
    bucket_g = assign_to_cells(cells_g, pins_g, min_share)

    final = np.zeros((height, width), dtype=bool)
    for index in range(min(len(cells_n), len(cells_g))):
        before = len(bucket_n.get(index, []))
        after = len(bucket_g.get(index, []))
        if before == after:
            continue
        if increase:
            for pin in bucket_g.get(index, []):
                final |= same_size(pin, width, height)
        else:
            region = same_size(cells_n[index], width, height)
            for pin in bucket_n.get(index, []):
                region |= same_size(pin, width, height)
            final |= solid_fill(region)
    return ctx.clean(final) if final.any() else final


def pushpins_divider_mask(ctx: StrategyContext, *,
                          cell_prompt: str = "black_divider",
                          rows: int = 3, cols: int = 5,
                          divider_width: int = 10) -> np.ndarray:
    """Missing-divider anomaly (SRS).

    The merged cell is the cell whose area is much larger than the median; the
    mask is the set of dividers that used to separate the cells it swallowed.
    """
    width, height = ctx.size
    cells_n = ctx.instances(ctx.normal, cell_prompt)
    cells_g = ctx.instances(ctx.generated, cell_prompt)
    if not cells_n or not cells_g:
        return np.zeros((height, width), dtype=bool)

    areas = np.array([float(c.sum()) for c in cells_g])
    median = float(np.median(areas))
    if median <= 0:
        return np.zeros((height, width), dtype=bool)

    final = np.zeros((height, width), dtype=bool)
    for cell, cell_area in zip(cells_g, areas):
        if cell_area <= median * 1.5:
            continue
        merged = same_size(cell, width, height)
        final |= missing_dividers(cells_n, merged, rows=rows, cols=cols,
                                  width=divider_width)
    return final


def missing_dividers(normal_cells: Sequence[np.ndarray], merged: np.ndarray,
                     rows: int, cols: int, width: int = 10) -> np.ndarray:
    """Draw the dividers between normal cells that the merged cell covers."""
    height, image_width = merged.shape
    ordered = sort_cells(normal_cells, rows, cols)
    covered: List[int] = []
    for index, cell in enumerate(ordered):
        centre = centroid(cell)
        if centre is not None:
            x, y = int(centre[0]), int(centre[1])
            if 0 <= y < height and 0 <= x < image_width and merged[y, x]:
                covered.append(index)

    if len(covered) < 2:
        covered = [index for index, cell in enumerate(ordered)
                   if int(np.logical_and(same_size(cell, image_width, height),
                                         merged).sum()) > 0.3 * max(1, int(cell.sum()))]

    out = np.zeros((height, image_width), dtype=bool)
    covered_set = set(covered)
    for index in covered:
        row, col = divmod(index, cols)
        right = index + 1
        if col + 1 < cols and right in covered_set:
            first = _box(ordered[index], image_width, height)
            second = _box(ordered[right], image_width, height)
            if first and second:
                x_mid = (first[2] + second[0]) // 2
                y1 = max(first[1], second[1])
                y2 = min(first[3], second[3])
                out[y1:y2, max(0, x_mid - width // 2):min(image_width, x_mid + width // 2)] = True
        down = index + cols
        if row + 1 < rows and down in covered_set:
            first = _box(ordered[index], image_width, height)
            second = _box(ordered[down], image_width, height)
            if first and second:
                y_mid = (first[3] + second[1]) // 2
                x1 = max(first[0], second[0])
                x2 = min(first[2], second[2])
                out[max(0, y_mid - width // 2):min(height, y_mid + width // 2), x1:x2] = True
    return out


def _box(mask: np.ndarray, width: int, height: int):
    from .postprocess import bbox

    return bbox(same_size(mask, width, height))


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------
def apply_strategy(name: str, ctx: StrategyContext, **kwargs) -> np.ndarray:
    """Run a named strategy."""
    table: dict[str, Callable[..., np.ndarray]] = {
        "SDS": symmetric_difference,
        "PUS": position_union,
        "CIS": instance_selection,
    }
    if name == "SRS":
        raise ValueError(
            "SRS is scene-specific; call the concrete rule "
            "(bag_minus_parts / pushpins_count_mask / pushpins_divider_mask)."
        )
    try:
        function = table[name.upper()]
    except KeyError:
        raise ValueError(f"Unknown strategy {name!r}; expected one of {STRATEGY_NAMES}") from None
    return function(ctx, **kwargs)


__all__ = [
    "STRATEGY_NAMES",
    "StrategyContext",
    "symmetric_difference",
    "position_union",
    "instance_selection",
    "bag_minus_parts",
    "pushpins_count_mask",
    "pushpins_divider_mask",
    "missing_dividers",
    "sort_cells",
    "assign_to_cells",
    "apply_strategy",
]
