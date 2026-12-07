"""Mask-free locality metrics.

Mask-based leakage is biased when a method puts the same anomaly on a *different
but equally legal* object of a multi-instance scene: the reference mask then
scores it as a leak even though the edit was legitimate. These metrics avoid the
mask entirely and cross-check the ablation conclusion:

``n_components``   number of changed connected components (>= 100 px)
``lcc_ratio``      largest component / all changed pixels (concentration)
``spread``         standard deviation of changed-pixel coordinates / image diagonal
``border_ratio``   changed fraction inside the outer 8% frame (global repaint probe)

An edit that respects its constraint has few components, a high ``lcc_ratio``, a
small ``spread`` and a near-zero ``border_ratio``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from PIL import Image

from ..utils.image import load_rgb


@dataclass
class LocalityConfig:
    tau: int = 8
    min_component_area: int = 100
    border_fraction: float = 0.08
    min_changed_pixels: int = 100


def locality(source_path: str, generated_path: str,
             config: Optional[LocalityConfig] = None) -> Optional[Dict[str, float]]:
    """Compute the four locality metrics for one image pair."""
    from scipy import ndimage

    config = config or LocalityConfig()
    generated = load_rgb(generated_path)
    width, height = generated.size
    source = load_rgb(source_path).resize((width, height), Image.BICUBIC)

    source_gray = np.asarray(source.convert("L"), dtype=np.float64)
    gen_gray = np.asarray(generated.convert("L"), dtype=np.float64)
    changed = np.abs(source_gray - gen_gray) > config.tau
    total = int(changed.sum())
    if total < config.min_changed_pixels:
        return None

    labels, count = ndimage.label(changed, structure=np.ones((3, 3)))
    sizes = np.asarray(ndimage.sum(changed, labels, range(1, count + 1)))
    big = sizes[sizes >= config.min_component_area]

    ys, xs = np.nonzero(changed)
    diagonal = float(np.hypot(height, width)) or 1.0
    spread = float(np.hypot(xs.std(), ys.std())) / diagonal

    border = max(1, int(round(config.border_fraction * min(height, width))))
    border_mask = np.zeros_like(changed)
    border_mask[:border, :] = True
    border_mask[-border:, :] = True
    border_mask[:, :border] = True
    border_mask[:, -border:] = True

    return {
        "n_components": int(len(big)),
        "lcc_ratio": round(float(big.max() / total), 5) if len(big) else 0.0,
        "spread": round(spread, 5),
        "border_ratio": round(float((changed & border_mask).sum()) / max(1, int(border_mask.sum())), 5),
        "changed_area_ratio": round(total / float(width * height), 5),
    }


def aggregate(rows) -> Dict[str, float]:
    """Mean of each locality metric over samples."""
    rows = [r for r in rows if r]
    if not rows:
        return {"n": 0}
    out: Dict[str, float] = {"n": len(rows)}
    for key in ("n_components", "lcc_ratio", "spread", "border_ratio",
                "changed_area_ratio"):
        out[key] = round(float(np.mean([r[key] for r in rows])), 5)
    return out


__all__ = ["LocalityConfig", "locality", "aggregate"]
