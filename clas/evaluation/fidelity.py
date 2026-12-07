"""Constraint fidelity: did the edit act inside its target and spare the rest?

For each sample the image is split into the target region ``T`` (the constructed
mask, dilated by a small margin to absorb the compositing boundary) and its
complement ``N``. Two families of numbers follow:

* **preservation** — SSIM and PSNR computed on ``N`` (and on the full image),
  which should stay close to the source when the edit respected the constraint;
* **change leakage** — the fraction of pixels whose grey level moved by more
  than ``tau``, reported separately inside ``T`` (``change_in_target``, should be
  high) and inside ``N`` (``leak_out_ratio``, should be low).

The report is deliberately per-region: a global SSIM can look healthy while the
edit is smeared over the whole image, which is exactly the failure mode the
negative constraints exist to prevent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from PIL import Image

from ..utils.image import load_mask, load_rgb, same_size


@dataclass
class FidelityConfig:
    #: Grey-level change threshold, in 0-255 units.
    tau: int = 8
    #: Pixels by which the target mask is dilated before computing ``N``.
    margin: int = 6
    #: Minimum area (pixels) of ``N`` for a sample to be scoreable.
    min_non_target: int = 100


def _grayscale(array: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(array).convert("L"), dtype=np.float64)


def _dilate(mask: np.ndarray, iterations: int) -> np.ndarray:
    if iterations <= 0:
        return mask
    from scipy import ndimage

    return ndimage.binary_dilation(mask, iterations=iterations)


def ssim_map(source_gray: np.ndarray, generated_gray: np.ndarray) -> np.ndarray:
    """Full SSIM map (Gaussian window, sigma 1.5, data range 0-255)."""
    from skimage.metrics import structural_similarity

    return structural_similarity(
        source_gray, generated_gray, data_range=255,
        gaussian_weights=True, sigma=1.5,
        use_sample_covariance=False, full=True,
    )[1]


def fidelity_score(
    source_path: str,
    generated_path: str,
    mask_path: Optional[str] = None,
    *,
    config: Optional[FidelityConfig] = None,
    want_lpips: bool = False,
    lpips_model: object = None,
) -> Optional[Dict[str, float]]:
    """Compute preservation and leakage metrics for one image pair."""
    config = config or FidelityConfig()
    generated = np.asarray(load_rgb(generated_path))
    height, width = generated.shape[:2]
    source = np.asarray(load_rgb(source_path).resize((width, height), Image.BICUBIC))

    if mask_path is not None:
        target = same_size(load_mask(mask_path), width, height)
        target = _dilate(target, config.margin)
    else:
        target = np.zeros((height, width), dtype=bool)
    non_target = ~target

    if int(non_target.sum()) < config.min_non_target:
        return None

    source_gray = _grayscale(source)
    generated_gray = _grayscale(generated)

    ssim_full_map = ssim_map(source_gray, generated_gray)
    result: Dict[str, float] = {
        "ssim_non_target": float(ssim_full_map[non_target].mean()),
        "ssim_full": float(ssim_full_map.mean()),
    }

    squared = (source.astype(np.float64) - generated.astype(np.float64)) ** 2
    mse_non_target = float(squared[non_target].mean() / 3.0)
    result["psnr_non_target"] = float(
        10.0 * np.log10(255.0 ** 2 / max(mse_non_target, 1e-9))
    )
    mse_full = float(squared.mean() / 3.0)
    result["psnr_full"] = float(10.0 * np.log10(255.0 ** 2 / max(mse_full, 1e-9)))

    changed = np.abs(source_gray - generated_gray) > config.tau
    result["leak_out_ratio"] = float((changed & non_target).sum()) / max(1, int(non_target.sum()))
    result["changed_area_ratio"] = float(changed.mean())

    if target.any():
        result["change_in_target"] = float((changed & target).sum()) / int(target.sum())
        result["ssim_in_target"] = float(ssim_full_map[target].mean())
        squared_in = squared[target].mean() / 3.0
        result["psnr_in_target"] = float(
            10.0 * np.log10(255.0 ** 2 / max(squared_in, 1e-9))
        )
    else:
        result["change_in_target"] = 0.0
        result["ssim_in_target"] = 1.0
        result["psnr_in_target"] = float("inf")

    result["target_area_ratio"] = float(target.mean())
    result["size"] = (width, height)  # type: ignore[assignment]

    if want_lpips and lpips_model is not None:
        result["lpips_full"] = _lpips(lpips_model, source, generated)

    return {key: (round(value, 5) if isinstance(value, float) else value)
            for key, value in result.items()}


def _lpips(model: object, source: np.ndarray, generated: np.ndarray) -> float:
    import torch

    def to_tensor(array: np.ndarray):
        scaled = array.astype(np.float32) / 127.5 - 1.0
        return torch.from_numpy(scaled.transpose(2, 0, 1))[None]

    with torch.no_grad():
        return float(model(to_tensor(source), to_tensor(generated)).item())  # type: ignore[operator]


def region_mean(values: Dict[str, Dict[str, float]], key: str) -> Dict[str, float]:
    """Mean of ``key`` over ``full`` / ``inside`` / ``outside`` entries."""
    return {region: round(float(np.mean([v[key] for v in per.values()])), 5)
            for region, per in values.items() if per}


__all__ = ["FidelityConfig", "fidelity_score", "ssim_map", "region_mean"]
