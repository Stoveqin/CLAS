"""Segmentation backends.

The pipeline talks to segmentation through a tiny protocol so that it can run
with SAM 3 in production and with a deterministic stub in unit tests::

    class Segmenter(Protocol):
        def instances(self, image, prompt) -> list[np.ndarray]: ...
        def union(self, image, prompt) -> np.ndarray: ...

:class:`Sam3Segmenter` wraps the official SAM 3 image processor. Import of the
``sam3`` package is deferred until the backend is actually instantiated, so the
rest of CLAS installs and tests without a GPU or the checkpoint.
"""

from __future__ import annotations

import os
from typing import List, Optional, Protocol, Sequence, runtime_checkable

import numpy as np
from PIL import Image

from ..utils.image import union as union_masks


@runtime_checkable
class Segmenter(Protocol):
    """Minimal text-prompted segmentation interface."""

    def instances(self, image: Image.Image, prompt: str) -> List[np.ndarray]:
        """All instance masks returned for ``prompt``."""

    def union(self, image: Image.Image, prompt: str) -> np.ndarray:
        """Union of all instance masks returned for ``prompt``."""


class Sam3Segmenter:
    """Adapter over the SAM 3 ``Sam3Processor``.

    Parameters
    ----------
    checkpoint:
        Path to ``sam3.pt``.
    device:
        ``"cuda"`` or ``"cpu"``.
    confidence:
        Detector confidence threshold.
    fp32:
        SAM 3 conflicts with bf16 autocast in its attention kernels; keep True.
    enhance:
        Apply CLAHE to the L channel before segmentation. This helps a lot on
        the low-light and blurry VID-AD conditions and leaves the mask geometry
        untouched because the enhancement is a per-pixel tone curve.
    """

    def __init__(
        self,
        checkpoint: str,
        device: str = "cuda",
        confidence: float = 0.5,
        fp32: bool = True,
        enhance: bool = False,
    ) -> None:
        self.checkpoint = checkpoint
        self.device = device
        self.confidence = confidence
        self.fp32 = fp32
        self.enhance = enhance
        self._processor = None
        self._cache: dict[int, object] = {}

    # -- model -------------------------------------------------------------
    def _load(self):
        if self._processor is not None:
            return self._processor
        if not os.path.exists(self.checkpoint):
            raise FileNotFoundError(
                f"SAM 3 checkpoint not found: {self.checkpoint}. "
                f"Download sam3.pt and point masking.checkpoint at it."
            )
        try:
            from sam3 import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ImportError(
                "The `sam3` package is required for mask construction. "
                "Install it from the official repository (see docs/masking.md)."
            ) from exc

        model = build_sam3_image_model(
            checkpoint_path=self.checkpoint, load_from_HF=False, device=self.device
        )
        if self.fp32:
            model = model.float()
        self._processor = Sam3Processor(
            model, confidence_threshold=self.confidence, device=self.device
        )
        return self._processor

    # -- preprocessing -----------------------------------------------------
    @staticmethod
    def _enhance(image: Image.Image) -> Image.Image:
        import cv2

        array = np.asarray(image.convert("RGB"))
        lab = cv2.cvtColor(array, cv2.COLOR_RGB2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        l_channel = clahe.apply(l_channel)
        merged = cv2.merge([l_channel, a_channel, b_channel])
        return Image.fromarray(cv2.cvtColor(merged, cv2.COLOR_LAB2RGB))

    def _prepare(self, image: Image.Image) -> Image.Image:
        image = image.convert("RGB")
        return self._enhance(image) if self.enhance else image

    # -- inference ---------------------------------------------------------
    def instances(self, image: Image.Image, prompt: str) -> List[np.ndarray]:
        processor = self._load()
        prepared = self._prepare(image)
        state = processor.set_image(prepared)
        try:
            output = processor.set_text_prompt(state=state, prompt=prompt)
        finally:
            processor.reset_all_prompts(state)

        masks = output.get("masks") if isinstance(output, dict) else None
        if masks is None or len(masks) == 0:
            return []
        array = masks[:, 0].cpu().numpy().astype(bool)
        return [array[i] for i in range(array.shape[0])]

    def union(self, image: Image.Image, prompt: str) -> np.ndarray:
        parts = self.instances(image, prompt)
        if not parts:
            return np.zeros((image.height, image.width), dtype=bool)
        return union_masks(parts, shape=(image.height, image.width))

    # -- caching -----------------------------------------------------------
    def cached_union(self, image: Image.Image, prompt: str,
                     key: object) -> np.ndarray:
        """Union with a per-image cache keyed on ``(key, prompt)``."""
        cache_key = (id(key), prompt)
        hit = self._cache.get(hash(cache_key))
        if hit is not None:
            return hit
        value = self.union(image, prompt)
        self._cache[hash(cache_key)] = value
        return value

    def clear_cache(self) -> None:
        self._cache.clear()


class ConstantSegmenter:
    """Deterministic stub: returns a fixed mask for every prompt.

    Useful for unit tests and for dry runs that exercise mask post-processing
    without a GPU. ``boxes`` maps prompt -> (x1, y1, x2, y2); unknown prompts
    yield an empty mask.
    """

    def __init__(self, boxes: Optional[dict[str, Sequence[int]]] = None,
                 shape: tuple[int, int] = (64, 64)) -> None:
        self.boxes = dict(boxes or {})
        self.shape = shape

    def _one(self, prompt: str, width: int, height: int) -> np.ndarray:
        mask = np.zeros((height, width), dtype=bool)
        box = self.boxes.get(prompt)
        if box is None:
            return mask
        x1, y1, x2, y2 = box
        mask[max(0, y1):min(height, y2), max(0, x1):min(width, x2)] = True
        return mask

    def instances(self, image: Image.Image, prompt: str) -> List[np.ndarray]:
        mask = self._one(prompt, image.width, image.height)
        return [mask] if mask.any() else []

    def union(self, image: Image.Image, prompt: str) -> np.ndarray:
        return self._one(prompt, image.width, image.height)


def build_segmenter(config, *, enhance: bool = False) -> Segmenter:
    """Construct the segmenter described by a :class:`clas.config.MaskConfig`."""
    return Sam3Segmenter(
        checkpoint=config.checkpoint,
        device=config.device,
        confidence=config.confidence,
        fp32=config.fp32,
        enhance=enhance,
    )


__all__ = ["Segmenter", "Sam3Segmenter", "ConstantSegmenter", "build_segmenter"]
