"""Morphological post-processing of masks.

This is ``Clean(.)`` from the paper: morphological opening plus a minimum
connected-component area filter, together with the solid-fill and convex-hull
helpers the scene-prior rules need.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def _u8(mask: np.ndarray) -> np.ndarray:
    return (np.asarray(mask).astype(np.uint8)) * 255


def _bool(mask: np.ndarray) -> np.ndarray:
    return np.asarray(mask) > 127


def clean(mask: np.ndarray, opening_kernel: int = 7,
          min_area: int = 50) -> np.ndarray:
    """Morphological opening followed by a minimum-area component filter.

    ``opening_kernel`` is the side of a square structuring element; ``min_area``
    is in pixels (theta in Eq. 3). A zero ``opening_kernel`` skips the opening.
    """
    import cv2

    binary = _u8(mask)
    if binary.max() == 0:
        return np.zeros_like(mask, dtype=bool)

    if opening_kernel and opening_kernel > 1:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (opening_kernel, opening_kernel)
        )
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    return _drop_small(binary, min_area)


def _drop_small(binary: np.ndarray, min_area: int) -> np.ndarray:
    import cv2

    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    out = np.zeros_like(binary)
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] >= max(1, min_area):
            out[labels == index] = 255
    return out > 127


def clean_ratio(mask: np.ndarray, opening_kernel: int = 7,
                min_area_ratio: float = 0.0015) -> np.ndarray:
    """Like :func:`clean` but the area threshold is a fraction of the image."""
    area = int(max(1, round(min_area_ratio * mask.shape[0] * mask.shape[1])))
    return clean(mask, opening_kernel=opening_kernel, min_area=area)


def close(mask: np.ndarray, kernel: int = 7) -> np.ndarray:
    import cv2

    if kernel <= 1:
        return np.asarray(mask).astype(bool)
    element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    return _bool(cv2.morphologyEx(_u8(mask), cv2.MORPH_CLOSE, element))


def dilate(mask: np.ndarray, kernel: int = 9) -> np.ndarray:
    import cv2

    element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, kernel), max(3, kernel)))
    return _bool(cv2.dilate(_u8(mask), element, iterations=1))


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill interior holes by flooding from the border."""
    import cv2

    binary = _u8(mask)
    height, width = binary.shape
    flood = binary.copy()
    canvas = np.zeros((height + 2, width + 2), np.uint8)
    cv2.floodFill(flood, canvas, (0, 0), 255)
    holes = cv2.bitwise_not(flood)
    return _bool(cv2.bitwise_or(binary, holes))


def convex_hull_fill(mask: np.ndarray, erode_kernel: int = 0) -> np.ndarray:
    """Fill the mask into the convex hull of its external contours.

    Used by the scene-prior rules where the annotated region is a whole cell or
    compartment: the contents must be covered even though SAM 3 only returns the
    container outline.
    """
    import cv2

    binary = _u8(mask)
    if binary.max() == 0:
        return np.zeros_like(mask, dtype=bool)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros_like(mask, dtype=bool)

    points = np.vstack([c.reshape(-1, 2) for c in contours])
    hull = cv2.convexHull(points)
    out = np.zeros_like(binary)
    cv2.drawContours(out, [hull], -1, 255, thickness=cv2.FILLED)

    if erode_kernel and erode_kernel > 1:
        element = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (erode_kernel, erode_kernel)
        )
        out = cv2.erode(out, element, iterations=1)
    return _bool(out)


def solid_fill(mask: np.ndarray, close_kernel: int = 15,
               use_hull: bool = True) -> np.ndarray:
    """Close then fill each component (hull or plain contour fill)."""
    import cv2

    binary = close(mask, kernel=close_kernel)
    if binary.max() == 0:
        return binary
    if use_hull:
        return convex_hull_fill(binary)
    source = _u8(binary)
    contours, _ = cv2.findContours(source, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(source)
    cv2.drawContours(out, contours, -1, 255, thickness=cv2.FILLED)
    return _bool(out)


def keep_largest_components(mask: np.ndarray, max_components: int = 1) -> np.ndarray:
    """Retain only the largest ``max_components`` connected components."""
    import cv2

    binary = _u8(mask)
    if binary.max() == 0:
        return np.zeros_like(mask, dtype=bool)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        return np.asarray(mask).astype(bool)
    order = sorted(range(1, count), key=lambda i: stats[i, cv2.CC_STAT_AREA], reverse=True)
    keep = set(order[:max_components])
    out = np.zeros_like(binary)
    for index in keep:
        out[labels == index] = 255
    return _bool(out)


def crop_right(mask: np.ndarray, keep_ratio: float = 0.85) -> np.ndarray:
    """Zero everything right of ``keep_ratio`` of the width (bag seal strips)."""
    out = np.asarray(mask).astype(bool).copy()
    cut = int(out.shape[1] * float(keep_ratio))
    out[:, cut:] = False
    return out


def bbox(mask: np.ndarray) -> Optional[tuple[int, int, int, int]]:
    """``(x1, y1, x2, y2)`` of the mask extent, or ``None`` when empty."""
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not rows.any() or not cols.any():
        return None
    y1, y2 = np.where(rows)[0][[0, -1]]
    x1, x2 = np.where(cols)[0][[0, -1]]
    return int(x1), int(y1), int(x2) + 1, int(y2) + 1


def bbox_fill(mask: np.ndarray, pad: int = 0) -> np.ndarray:
    """Fill the axis-aligned bounding box of ``mask``."""
    box = bbox(mask)
    out = np.zeros(mask.shape, dtype=bool)
    if box is None:
        return out
    x1, y1, x2, y2 = box
    height, width = mask.shape
    out[max(0, y1 - pad):min(height, y2 + pad),
        max(0, x1 - pad):min(width, x2 + pad)] = True
    return out


def area(mask: np.ndarray) -> int:
    return int(np.asarray(mask).sum())


def centroid(mask: np.ndarray) -> Optional[tuple[float, float]]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return float(xs.mean()), float(ys.mean())


__all__ = [
    "clean",
    "clean_ratio",
    "close",
    "dilate",
    "fill_holes",
    "convex_hull_fill",
    "solid_fill",
    "keep_largest_components",
    "crop_right",
    "bbox",
    "bbox_fill",
    "area",
    "centroid",
]
