"""Distribution-level generation quality: LPIPS, FID and KID.

All three compare a *synthetic* set with a *real* reference set at 256x256. The
implementations here avoid a heavy dependency on ``pytorch-fid`` / ``torchmetrics``
by computing the Fréchet distance and the MMD directly from Inception features,
which keeps the code short and the numbers reproducible.

LPIPS is evaluated pairwise (source vs generated) and is therefore reported as a
mean over samples; FID and KID compare the two *sets* and are reported once per
category.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np


@dataclass
class MetricConfig:
    #: All images are compared at this square resolution.
    resolution: int = 256
    #: Batch size for feature extraction.
    batch_size: int = 32
    device: str = "cuda"


# ---------------------------------------------------------------------------
# Perceptual distance
# ---------------------------------------------------------------------------
def load_lpips(device: str = "cuda", net: str = "alex") -> object:
    """Load the LPIPS model (requires the ``lpips`` package)."""
    try:
        import lpips
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "LPIPS needs the `lpips` package: pip install lpips torch torchvision"
        ) from exc
    return lpips.LPIPS(net=net, verbose=False).eval().to(device)


def _to_tensor(images: Sequence[np.ndarray], device: str):
    import torch

    stacked = np.stack([
        (np.asarray(image, dtype=np.float32) / 127.5 - 1.0).transpose(2, 0, 1)
        for image in images
    ])
    return torch.from_numpy(stacked).to(device)


def lpips_pairs(model: object, pairs: Iterable[tuple[np.ndarray, np.ndarray]],
                config: Optional[MetricConfig] = None) -> float:
    """Mean LPIPS over image pairs."""
    config = config or MetricConfig()
    import torch

    values: List[float] = []
    buffer_a: List[np.ndarray] = []
    buffer_b: List[np.ndarray] = []
    for first, second in pairs:
        buffer_a.append(first)
        buffer_b.append(second)
        if len(buffer_a) >= config.batch_size:
            values.extend(_lpips_batch(model, buffer_a, buffer_b, config.device))
            buffer_a, buffer_b = [], []
    if buffer_a:
        values.extend(_lpips_batch(model, buffer_a, buffer_b, config.device))
    return float(np.mean(values)) if values else float("nan")


def _lpips_batch(model: object, first: List[np.ndarray],
                 second: List[np.ndarray], device: str) -> List[float]:
    import torch

    with torch.no_grad():
        output = model(_to_tensor(first, device), _to_tensor(second, device))
    return [float(x) for x in output.flatten().cpu().numpy()]


# ---------------------------------------------------------------------------
# Feature extraction for FID / KID
# ---------------------------------------------------------------------------
class InceptionFeatures:
    """Inception-v3 pool features (the convention used by FID and KID)."""

    def __init__(self, device: str = "cuda", resolution: int = 256,
                 batch_size: int = 32) -> None:
        self.device = device
        self.resolution = resolution
        self.batch_size = batch_size
        self._model = None

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            from torchvision.models import inception_v3
            from torchvision.models.inception import Inception_V3_Weights
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "FID / KID need torchvision: pip install torch torchvision"
            ) from exc
        weights = Inception_V3_Weights.IMAGENET1K_V1
        model = inception_v3(weights=weights, transform_input=False, aux_logits=True)
        model.fc = _Identity()
        model.eval().to(self.device)
        self._model = model
        self._weights = weights
        return model

    def _preprocess(self, images: Sequence[np.ndarray]):
        import torch

        try:
            from torchvision.models.inception import Inception_V3_Weights
            weights = Inception_V3_Weights.IMAGENET1K_V1
            mean = np.array(weights.transforms().mean)
            std = np.array(weights.transforms().std)
            size = weights.transforms().resize_size[0]
        except Exception:  # pragma: no cover - older torchvision
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            size = 299

        batch = []
        for image in images:
            resized = _resize_square(image, size)
            normalised = (resized.astype(np.float32) / 255.0 - mean) / std
            batch.append(normalised.transpose(2, 0, 1).astype(np.float32))
        return torch.from_numpy(np.stack(batch)).to(self.device)

    def features(self, images: Sequence[np.ndarray]) -> np.ndarray:
        """Return ``(N, D)`` pooled features."""
        import torch

        model = self._load()
        chunks: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(images), self.batch_size):
                batch = images[start:start + self.batch_size]
                logits = model(self._preprocess(batch))
                chunks.append(logits.cpu().numpy())
        return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 2048))


class _Identity:
    def __call__(self, x):  # noqa: D401 - torch module replacement
        return x

    def __repr__(self) -> str:  # pragma: no cover
        return "Identity()"


def _resize_square(image: np.ndarray, size: int) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.fromarray(image).convert("RGB").resize((size, size), Image.BICUBIC))


# ---------------------------------------------------------------------------
# FID / KID
# ---------------------------------------------------------------------------
def frechet_distance(real: np.ndarray, generated: np.ndarray,
                     eps: float = 1e-6) -> float:
    """Fréchet distance between two Gaussian fits of the features."""
    from scipy import linalg

    mu_real, mu_gen = real.mean(axis=0), generated.mean(axis=0)
    sigma_real = np.cov(real, rowvar=False)
    sigma_gen = np.cov(generated, rowvar=False)

    diff = mu_real - mu_gen
    product = sigma_real @ sigma_gen
    # Symmetrise for numerical stability before the matrix square root.
    product = (product + product.T) / 2.0
    eigenvalues, eigenvectors = linalg.eigh(product)
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    sqrt_product = eigenvectors @ np.diag(np.sqrt(eigenvalues)) @ eigenvectors.T
    trace_term = np.trace(sigma_real + sigma_gen - 2.0 * sqrt_product)
    return float(diff @ diff + trace_term + eps)


def kid_mmd(real: np.ndarray, generated: np.ndarray,
            degree: int = 3, gamma: Optional[float] = None,
            coef0: float = 1.0) -> float:
    """Unbiased squared MMD with a polynomial kernel (KID).

    ``gamma`` defaults to ``1 / D`` as in the reference implementation. The
    diagonal of the kernel matrices is excluded, which is what makes the
    estimator unbiased and therefore preferable to FID at small sample sizes.
    """
    n, m = len(real), len(generated)
    if n < 2 or m < 2:
        return float("nan")

    gamma = gamma or 1.0 / real.shape[1]
    xx = (real @ real.T) * gamma + coef0
    yy = (generated @ generated.T) * gamma + coef0
    xy = (real @ generated.T) * gamma + coef0
    k_xx = np.power(xx, degree)
    k_yy = np.power(yy, degree)
    k_xy = np.power(xy, degree)

    sum_xx = (k_xx.sum() - np.trace(k_xx)) / (n * (n - 1))
    sum_yy = (k_yy.sum() - np.trace(k_yy)) / (m * (m - 1))
    sum_xy = k_xy.mean()
    return float(sum_xx + sum_yy - 2.0 * sum_xy)


@dataclass
class SetMetrics:
    """FID and KID for one synthetic-vs-real comparison."""

    fid: float
    kid: float
    n_real: int
    n_synthetic: int

    def to_dict(self) -> Dict[str, float]:
        return {
            "fid": round(self.fid, 4) if math.isfinite(self.fid) else None,
            "kid": round(self.kid * 100, 4) if math.isfinite(self.kid) else None,
            "n_real": self.n_real,
            "n_synthetic": self.n_synthetic,
        }


def set_metrics(real_images: Sequence[np.ndarray],
                synthetic_images: Sequence[np.ndarray],
                *,
                extractor: Optional[InceptionFeatures] = None,
                device: str = "cuda",
                resolution: int = 256) -> SetMetrics:
    """Compute FID and KID between two image sets.

    KID is returned multiplied by 100, matching the scaling used in the paper.
    """
    if len(real_images) < 2 or len(synthetic_images) < 2:
        return SetMetrics(float("nan"), float("nan"),
                          len(real_images), len(synthetic_images))

    extractor = extractor or InceptionFeatures(device=device, resolution=resolution)
    real_features = extractor.features(real_images)
    synthetic_features = extractor.features(synthetic_images)

    if real_features.shape[0] < 2 or synthetic_features.shape[0] < 2:
        return SetMetrics(float("nan"), float("nan"),
                          len(real_images), len(synthetic_images))

    return SetMetrics(
        fid=frechet_distance(real_features, synthetic_features),
        kid=kid_mmd(real_features, synthetic_features),
        n_real=len(real_images),
        n_synthetic=len(synthetic_images),
    )


__all__ = [
    "MetricConfig",
    "load_lpips",
    "lpips_pairs",
    "InceptionFeatures",
    "frechet_distance",
    "kid_mmd",
    "SetMetrics",
    "set_metrics",
]
