"""The change hint used by the instance-selection strategy.

Defined in Eq. 7-10 of the paper::

    H = alpha * (dL + dE) + beta * dAB

    dL  = |L_norm  - L_gen|
    dAB = (|A_norm - A_gen| + |B_norm - B_gen|) / 2
    dE  = |E_norm  - E_gen|          (Canny edge maps)

with ``alpha = 0.3`` and ``beta = 0.7``. Luminance and edges share ``alpha``
because both respond to the same intensity discontinuity, while the chromatic
term receives the larger weight: it is the most stable cue under the low-light,
blurry and mesh/cable-background conditions of VID-AD.

The hint is a *localisation* cue, not a mask. It is binarised with an adaptive
threshold and then used to decide which SAM 3 instances to keep (Eq. 12).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from PIL import Image

from .postprocess import clean, close, keep_largest_components


@dataclass
class ChangeHintConfig:
    """Weights and thresholds of the change hint."""

    alpha: float = 0.3
    beta: float = 0.7
    #: Binarisation threshold tau.
    threshold: float = 34.0
    #: Minimum component area theta_h, in pixels.
    min_area: int = 50
    #: Aspect-ratio guard: thin elongated components below ``min_area*4`` are noise.
    max_line_aspect: float = 10.0
    #: If the binarised hint is smaller than this, retry with a softer threshold.
    relaxation_ratio: float = 0.45
    gaussian_blur: int = 5
    canny_low: int = 40
    canny_high: int = 100


#: Per-capture-condition overrides. Low-light and blurry captures compress the
#: intensity range, so a threshold tuned on white-background scenes misses them.
CONDITION_PROFILES: Dict[str, Dict[str, float]] = {
    "": {"threshold": 34.0, "min_area": 50, "relaxation_ratio": 0.65},
    "_Low-light_CD": {"threshold": 10.0, "min_area": 15, "relaxation_ratio": 0.45},
    "_Blurry_CD": {"threshold": 12.0, "min_area": 20, "relaxation_ratio": 0.50},
    "_Cable_BG": {"threshold": 16.0, "min_area": 25, "relaxation_ratio": 0.60},
    "_Mesh_BG": {"threshold": 16.0, "min_area": 25, "relaxation_ratio": 0.60},
}


def profile_for(condition: str, base: Optional[ChangeHintConfig] = None) -> ChangeHintConfig:
    """Return the hint configuration for a capture condition."""
    base = base or ChangeHintConfig()
    override = CONDITION_PROFILES.get(condition, {})
    return ChangeHintConfig(
        alpha=base.alpha,
        beta=base.beta,
        threshold=float(override.get("threshold", base.threshold)),
        min_area=int(override.get("min_area", base.min_area)),
        max_line_aspect=base.max_line_aspect,
        relaxation_ratio=float(override.get("relaxation_ratio", base.relaxation_ratio)),
        gaussian_blur=base.gaussian_blur,
        canny_low=base.canny_low,
        canny_high=base.canny_high,
    )


def _components(raw: np.ndarray, min_area: int, max_line_aspect: float) -> np.ndarray:
    """Open/close, then keep components above ``min_area`` and not line-like."""
    import cv2

    binary = (raw.astype(np.uint8)) * 255
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    out = np.zeros_like(binary)
    for index in range(1, count):
        component_area = stats[index, cv2.CC_STAT_AREA]
        width = stats[index, cv2.CC_STAT_WIDTH]
        height = stats[index, cv2.CC_STAT_HEIGHT]
        if component_area < min_area:
            continue
        aspect = max(width / max(height, 1), height / max(width, 1))
        if aspect > max_line_aspect and component_area < min_area * 4:
            continue
        out[labels == index] = 255
    return out > 127


def change_score(normal: Image.Image, generated: Image.Image,
                 config: Optional[ChangeHintConfig] = None) -> np.ndarray:
    """Continuous change score ``H`` (Eq. 7), same size as ``generated``."""
    import cv2

    config = config or ChangeHintConfig()
    width, height = generated.size
    normal_np = np.asarray(normal.convert("RGB").resize((width, height), Image.BICUBIC))
    gen_np = np.asarray(generated.convert("RGB"))

    k = config.gaussian_blur
    normal_blur = cv2.GaussianBlur(normal_np, (k, k), 0)
    gen_blur = cv2.GaussianBlur(gen_np, (k, k), 0)

    normal_lab = cv2.cvtColor(normal_blur, cv2.COLOR_RGB2LAB).astype(np.int16)
    gen_lab = cv2.cvtColor(gen_blur, cv2.COLOR_RGB2LAB).astype(np.int16)

    diff_l = np.abs(normal_lab[..., 0] - gen_lab[..., 0]).astype(np.float32)
    diff_ab = (
        np.abs(normal_lab[..., 1] - gen_lab[..., 1])
        + np.abs(normal_lab[..., 2] - gen_lab[..., 2])
    ).astype(np.float32) / 2.0

    normal_gray = cv2.cvtColor(normal_blur, cv2.COLOR_RGB2GRAY)
    gen_gray = cv2.cvtColor(gen_blur, cv2.COLOR_RGB2GRAY)
    normal_edge = cv2.Canny(normal_gray, config.canny_low, config.canny_high)
    gen_edge = cv2.Canny(gen_gray, config.canny_low, config.canny_high)
    diff_edge = cv2.absdiff(normal_edge, gen_edge).astype(np.float32)

    return config.alpha * (diff_l + diff_edge) + config.beta * diff_ab


def change_hint(normal: Image.Image, generated: Image.Image,
                config: Optional[ChangeHintConfig] = None) -> np.ndarray:
    """Binarised, cleaned change hint ``H_binary`` (Eq. 11)."""
    config = config or ChangeHintConfig()
    score = change_score(normal, generated, config)

    raw = score > config.threshold
    if int(raw.sum()) < config.min_area:
        softer = max(5.0, config.threshold * config.relaxation_ratio)
        raw = score > softer

    return _components(raw, config.min_area, config.max_line_aspect)


def overlap_ratio(instance: np.ndarray, hint: np.ndarray) -> float:
    """``|S ∩ H| / |S|`` -- the fraction of an instance inside the hint."""
    total = int(instance.sum())
    if total == 0:
        return 0.0
    return float(np.logical_and(instance, hint).sum()) / total


def select_by_hint(instances, hint: np.ndarray, delta: float = 0.7):
    """Keep instances whose overlap with the hint exceeds ``delta`` (Eq. 12)."""
    kept = [inst for inst in instances if overlap_ratio(inst, hint) > delta]
    return kept


def hint_fallback(normal: Image.Image, generated: Image.Image,
                  config: Optional[ChangeHintConfig] = None,
                  max_components: int = 1) -> np.ndarray:
    """Cleaned hint restricted to its largest component(s), as a last resort."""
    config = config or ChangeHintConfig()
    hint = change_hint(normal, generated, config)
    hint = keep_largest_components(hint, max_components=max_components)
    return clean(hint, opening_kernel=3, min_area=config.min_area)


__all__ = [
    "ChangeHintConfig",
    "CONDITION_PROFILES",
    "profile_for",
    "change_score",
    "change_hint",
    "overlap_ratio",
    "select_by_hint",
    "hint_fallback",
    "close",
]
