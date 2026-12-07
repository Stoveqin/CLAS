"""Scene-prior mask rules (strategy SRS).

Some categories admit a structural prior that a text prompt cannot express, so
the mask follows that prior instead of segmentation alone:

* **pushpins** — normal and anomalous images are aligned by a ``3 x 5`` grid;
  cells whose pin count changed are located. A decrease fills the whole cell and
  its pins with a solid hull; an increase marks only the pin instances that
  appeared in the cell. A missing divider marks the dividers that used to
  separate the cells the merged cell swallowed.
* **screw_bag** — for a decrease, segment the plastic bag and subtract every
  surviving part, dilated to cover its attachment area (Eq. 4).

Rules are registered per ``(scene, anomaly_type)`` and carry the SAM 3 prompt
lists they rely on, so adding a category means adding a dataclass entry rather
than editing the dispatcher.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Sequence

import numpy as np

from .strategies import (
    StrategyContext,
    bag_minus_parts,
    pushpins_count_mask,
    pushpins_divider_mask,
)

RuleFn = Callable[[StrategyContext], np.ndarray]


@dataclass
class SceneRule:
    """One scene-specific mask rule."""

    strategy: str
    prompts: Sequence[str]
    fn: RuleFn
    #: Anomaly types in the prompt library this rule applies to.
    anomaly_types: Sequence[str] = field(default_factory=tuple)
    note: str = ""

    def applies_to(self, anomaly_type: str) -> bool:
        return anomaly_type in self.anomaly_types


# ---------------------------------------------------------------------------
# LOCO: pushpins
# ---------------------------------------------------------------------------
PUSHPINS_PINS = "pushpins"
PUSHPINS_DIVIDER = "black_divider"


def _pushpins_increase(ctx: StrategyContext) -> np.ndarray:
    return pushpins_count_mask(ctx, increase=True,
                               cell_prompt=PUSHPINS_DIVIDER,
                               pin_prompt=PUSHPINS_PINS)


def _pushpins_decrease(ctx: StrategyContext) -> np.ndarray:
    return pushpins_count_mask(ctx, increase=False,
                               cell_prompt=PUSHPINS_DIVIDER,
                               pin_prompt=PUSHPINS_PINS)


def _pushpins_divider(ctx: StrategyContext) -> np.ndarray:
    return pushpins_divider_mask(ctx, cell_prompt=PUSHPINS_DIVIDER)


# ---------------------------------------------------------------------------
# LOCO: screw_bag
# ---------------------------------------------------------------------------
BAG_PROMPTS = ("plastic_bag", "plastic bag")
BAG_PARTS = ("screw", "hexagon_nut", "ring_washer")


def _bag_decrease(ctx: StrategyContext) -> np.ndarray:
    return bag_minus_parts(ctx, BAG_PROMPTS, BAG_PARTS)


def _washer_increase(ctx: StrategyContext) -> np.ndarray:
    """Washer increase: keep washer instances that are not actually nuts.

    SAM 3 often labels a nut as ``ring_washer``; instances mostly covered by the
    nut mask are dropped at instance level rather than pixel level, so a washer
    sitting next to a nut survives intact.
    """
    import cv2

    width, height = ctx.size
    washers = ctx.instances(ctx.generated, "ring_washer")
    nuts = ctx.segmenter.union(ctx.generated, "hexagon_nut")
    from ..utils.image import same_size

    nuts = same_size(nuts, width, height)
    nut_mask = cv2.dilate((nuts.astype(np.uint8)) * 255,
                          np.ones((5, 5), np.uint8), 1) > 127

    final = np.zeros((height, width), dtype=bool)
    for instance in washers:
        total = int(instance.sum())
        if total == 0:
            continue
        ratio = int(np.logical_and(instance, nut_mask).sum()) / total
        if ratio > 0.25:
            continue
        final |= instance
    return ctx.clean(final)


def _part_increase(prompt: str) -> RuleFn:
    """Build a rule that marks the added ``prompt`` instances in the edit."""

    def _rule(context: StrategyContext) -> np.ndarray:
        width, height = context.size
        from ..utils.image import same_size

        mask = same_size(context.segmenter.union(context.generated, prompt),
                         width, height)
        return context.clean(mask)

    _rule.__name__ = f"part_increase[{prompt}]"
    return _rule


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
def _build_registry() -> Dict[tuple[str, str], SceneRule]:
    registry: Dict[tuple[str, str], SceneRule] = {}

    def add(scene: str, rule: SceneRule) -> None:
        for anomaly_type in rule.anomaly_types:
            registry[(scene, anomaly_type)] = rule

    # pushpins -------------------------------------------------------------
    add("pushpins", SceneRule(
        strategy="SRS", prompts=(PUSHPINS_DIVIDER, PUSHPINS_PINS),
        fn=_pushpins_increase,
        anomaly_types=("more_pushpins_one_cell", "more_pushpins_multiple_cells",
                       "uneven_pushpin_distribution",
                       "单格图钉数量增加", "多格图钉增加", "数量分布不均"),
        note="increase: mark the pin instances inside the affected cells",
    ))
    add("pushpins", SceneRule(
        strategy="SRS", prompts=(PUSHPINS_DIVIDER, PUSHPINS_PINS),
        fn=_pushpins_decrease,
        anomaly_types=("fewer_pushpins", "图钉数量减少"),
        note="decrease: fill the whole affected cell together with its pins",
    ))
    add("pushpins", SceneRule(
        strategy="SRS", prompts=(PUSHPINS_DIVIDER,),
        fn=_pushpins_divider,
        anomaly_types=("divider_missing", "隔板缺失"),
        note="missing divider: mark the dividers between the swallowed cells",
    ))

    # screw_bag ------------------------------------------------------------
    decrease_types = (
        "fewer_screws", "fewer_nuts", "fewer_washers",
        "fewer_long_screws", "fewer_short_screws",
        "螺丝数量减少", "螺母数量减少", "垫圈数量减少",
        "长螺丝数量减少", "短螺丝数量减少",
    )
    add("screw_bag", SceneRule(
        strategy="SRS", prompts=tuple(BAG_PROMPTS) + BAG_PARTS,
        fn=_bag_decrease,
        anomaly_types=decrease_types,
        note="decrease: bag interior minus surviving (dilated) parts, Eq. 4",
    ))
    add("screw_bag", SceneRule(
        strategy="SRS", prompts=("ring_washer", "hexagon_nut"),
        fn=_washer_increase,
        anomaly_types=("more_washers", "垫圈数量增加"),
        note="washer increase: instance-level filtering against the nut mask",
    ))
    for anomaly_type, prompt in (
        ("more_nuts", "hexagon_nut"), ("螺母数量增加", "hexagon_nut"),
        ("more_screws", "screw"), ("螺丝数量增加", "screw"),
        ("more_long_screws", "screw"), ("长螺丝数量增加", "screw"),
        ("more_short_screws", "screw"), ("短螺丝数量增加", "screw"),
        ("extra_part_of_same_kind", "screw"), ("混入同类多余零件", "screw"),
    ):
        add("screw_bag", SceneRule(
            strategy="SRS", prompts=(prompt,),
            fn=_part_increase(prompt),
            anomaly_types=(anomaly_type,),
            note=f"increase: mark the added {prompt} instances",
        ))

    return registry


_REGISTRY: Optional[Dict[tuple[str, str], SceneRule]] = None


def scene_rules() -> Dict[tuple[str, str], SceneRule]:
    """The registry of ``(scene, anomaly_type) -> SceneRule``."""
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = _build_registry()
    return _REGISTRY


def find_rule(scene: str, anomaly_type: str) -> Optional[SceneRule]:
    """Return the scene-prior rule for a type, or ``None`` when there is none."""
    return scene_rules().get((scene, anomaly_type))


def register_rule(scene: str, rule: SceneRule) -> None:
    """Add or override a scene rule (used by downstream projects)."""
    for anomaly_type in rule.anomaly_types:
        scene_rules()[(scene, anomaly_type)] = rule


__all__ = [
    "SceneRule",
    "PUSHPINS_PINS",
    "PUSHPINS_DIVIDER",
    "BAG_PROMPTS",
    "BAG_PARTS",
    "scene_rules",
    "find_rule",
    "register_rule",
]
