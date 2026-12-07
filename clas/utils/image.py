"""Image helpers shared by generation, masking and evaluation."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

IMG_EXTS: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")


def load_rgb(path: str | Path) -> Image.Image:
    """Open an image and force RGB."""
    return Image.open(path).convert("RGB")


def load_mask(path: str | Path) -> np.ndarray:
    """Open a single-channel mask as a boolean array."""
    return np.asarray(Image.open(path).convert("L")) > 127


def resize_max_side(img: Image.Image, max_side: int) -> Image.Image:
    """Down-scale so the longest side is at most ``max_side`` (no up-scaling)."""
    width, height = img.size
    if max_side <= 0 or max(width, height) <= max_side:
        return img
    scale = max_side / float(max(width, height))
    size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return img.resize(size, Image.LANCZOS)


def to_jpeg_bytes(img: Image.Image, quality: int = 90) -> bytes:
    buffer = io.BytesIO()
    img.convert("RGB").save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def encode_image(img: Image.Image, quality: int = 90) -> tuple[str, str]:
    """Return ``(base64_payload, mime_type)`` for a data URL."""
    payload = base64.b64encode(to_jpeg_bytes(img, quality)).decode("ascii")
    return payload, "image/jpeg"


def encode_path(path: str | Path, max_side: int = 1024,
                quality: int = 90) -> tuple[str, str]:
    """Load, down-scale and encode an image file for an API request."""
    img = resize_max_side(load_rgb(path), max_side)
    return encode_image(img, quality)


def decode_image(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data)).convert("RGB")


def save_mask(mask: np.ndarray, path: str | Path) -> None:
    """Write a boolean mask as an 8-bit 0/255 PNG."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    array = (np.asarray(mask).astype(np.uint8)) * 255
    Image.fromarray(array, mode="L").save(path)


def save_overlay(image: Image.Image, mask: np.ndarray, path: str | Path,
                 colour: Tuple[int, int, int] = (255, 0, 0),
                 alpha: float = 0.45) -> None:
    """Write the anomalous image with the mask painted on top."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    base = np.asarray(image.convert("RGB")).astype(np.float32)
    tint = np.zeros_like(base)
    tint[..., 0], tint[..., 1], tint[..., 2] = colour
    weight = mask[..., None].astype(np.float32) * float(alpha)
    blended = (base * (1.0 - weight) + tint * weight).clip(0, 255).astype(np.uint8)
    Image.fromarray(blended).save(path)


def same_size(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    """Nearest-neighbour resize of a boolean mask to ``(width, height)``."""
    if mask.shape == (height, width):
        return mask
    resized = Image.fromarray(mask.astype(np.uint8) * 255).resize(
        (width, height), Image.NEAREST
    )
    return np.asarray(resized) > 127


def union(masks: Iterable[np.ndarray], shape: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """Union of boolean masks, resized to ``shape = (H, W)`` when given."""
    result: Optional[np.ndarray] = None
    for mask in masks:
        if shape is not None:
            mask = same_size(mask, shape[1], shape[0])
        result = mask.copy() if result is None else (result | mask)
    if result is None:
        if shape is None:
            raise ValueError("union() needs at least one mask or an explicit shape")
        return np.zeros(shape, dtype=bool)
    return result


def list_images(directory: str | Path, exts: Sequence[str] = IMG_EXTS,
                sort: bool = True) -> List[Path]:
    """List image files directly inside ``directory``."""
    directory = Path(directory)
    if not directory.is_dir():
        return []
    items = [p for p in directory.iterdir() if p.suffix.lower() in exts and p.is_file()]
    return sorted(items) if sort else items


def iter_images(root: str | Path, exts: Sequence[str] = IMG_EXTS) -> Iterator[Path]:
    """Recursively yield image files under ``root``."""
    root = Path(root)
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in exts:
            yield path


def numeric_prefix(stem: str) -> Optional[str]:
    """Leading digits of a filename, used to match an edit back to its source."""
    digits = ""
    for char in stem:
        if char.isdigit():
            digits += char
        else:
            break
    return digits or None


def find_reference(directory: str | Path, stem_index: Optional[str],
                   exts: Sequence[str] = IMG_EXTS) -> Optional[Path]:
    """Find ``<stem_index>.<ext>`` in ``directory``, trying every extension."""
    if not stem_index:
        return None
    directory = Path(directory)
    for ext in exts:
        candidate = directory / f"{stem_index}{ext}"
        if candidate.exists():
            return candidate
    # Fall back to an exact stem match ignoring extension case.
    for path in directory.glob(f"{stem_index}.*"):
        if path.suffix.lower() in exts:
            return path
    return None


def side_by_side(images: Sequence[Image.Image],
                 labels: Optional[Sequence[str]] = None,
                 pad: int = 8) -> Image.Image:
    """Compose images horizontally (for qualitative figures)."""
    if not images:
        raise ValueError("side_by_side needs at least one image")
    height = max(img.height for img in images)
    widths = [int(img.width * height / img.height) for img in images]
    total = sum(widths) + pad * (len(images) - 1)
    canvas = Image.new("RGB", (total, height), (255, 255, 255))
    x = 0
    for img, width in zip(images, widths):
        canvas.paste(img.resize((width, height), Image.LANCZOS), (x, 0))
        x += width + pad
    return canvas


__all__ = [
    "IMG_EXTS",
    "load_rgb",
    "load_mask",
    "resize_max_side",
    "to_jpeg_bytes",
    "encode_image",
    "encode_path",
    "decode_image",
    "save_mask",
    "save_overlay",
    "same_size",
    "union",
    "list_images",
    "iter_images",
    "numeric_prefix",
    "find_reference",
    "side_by_side",
]
