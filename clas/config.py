"""Configuration objects for CLAS.

All runtime configuration is expressed as small dataclasses that can be built
from a YAML file, from a plain dict, or from defaults. Credentials are *never*
stored in YAML: they are read from environment variables instead, so a config
file is safe to commit and share.

Environment variables
---------------------
``CLAS_EDIT_BASE_URL``   Overrides ``EditAPIConfig.base_url``.
``CLAS_EDIT_API_KEY``    API key for the editing model (required at call time).
``CLAS_JUDGE_BASE_URL``  Overrides ``JudgeConfig.base_url``.
``CLAS_JUDGE_API_KEY``   API key for the VLM judge (required at call time).
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_EDIT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_JUDGE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


# ---------------------------------------------------------------------------
# API endpoints
# ---------------------------------------------------------------------------
@dataclass
class EditAPIConfig:
    """Endpoint serving the instruction-following image editing model."""

    base_url: str = DEFAULT_EDIT_BASE_URL
    model: str = "gpt-image-2"
    api_key_env: str = "CLAS_EDIT_API_KEY"
    timeout: int = 300
    max_http_retries: int = 3
    verify_tls: bool = True
    #: Optional HTTP(S) proxy, e.g. ``http://127.0.0.1:7890``.
    proxy: Optional[str] = None

    @property
    def api_key(self) -> str:
        key = os.environ.get(self.api_key_env, "").strip()
        if not key:
            raise RuntimeError(
                f"Missing API key: set the {self.api_key_env} environment variable "
                f"(see .env.example)."
            )
        return key

    def chat_completions_url(self) -> str:
        base = os.environ.get("CLAS_EDIT_BASE_URL", self.base_url).rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"


@dataclass
class JudgeConfig:
    """Endpoint serving the vision-language quality judge."""

    base_url: str = DEFAULT_JUDGE_BASE_URL
    model: str = "qwen-vl-max"
    api_key_env: str = "CLAS_JUDGE_API_KEY"
    timeout: int = 300
    max_http_retries: int = 3
    temperature: float = 0.0

    @property
    def api_key(self) -> str:
        key = os.environ.get(self.api_key_env, "").strip()
        if not key:
            raise RuntimeError(
                f"Missing API key: set the {self.api_key_env} environment variable "
                f"(see .env.example)."
            )
        return key

    def chat_completions_url(self) -> str:
        base = os.environ.get("CLAS_JUDGE_BASE_URL", self.base_url).rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------
@dataclass
class GenerationConfig:
    """Knobs for one generation run."""

    #: Longest side sent to the editing model; larger inputs are down-scaled.
    max_side: int = 1024
    jpeg_quality: int = 90
    #: Number of *extra* attempts after a failed quality check (K in the paper).
    max_regenerations: int = 2
    #: How many variants to draw per source image.
    samples_per_image: int = 1
    #: ``conservative`` | ``relayout`` | ``diverse`` (normal-image branch only).
    normal_variation: str = "relayout"
    #: If True, re-generate even when the target file already exists.
    force: bool = False
    #: Random seed for placeholder sampling.
    seed: Optional[int] = None

    def n_attempts(self, judge_enabled: bool = True) -> int:
        return (self.max_regenerations + 1) if judge_enabled else 1


# ---------------------------------------------------------------------------
# Masking
# ---------------------------------------------------------------------------
@dataclass
class MaskConfig:
    """Knobs for SAM 3 mask construction and post-processing."""

    #: Path to the SAM 3 checkpoint (``sam3.pt``).
    checkpoint: str = "checkpoints/sam3.pt"
    device: str = "cuda"
    confidence: float = 0.5
    #: SAM 3 needs fp32; bf16 autocast conflicts with its attention kernels.
    fp32: bool = True
    #: Morphological opening kernel used by ``Clean(.)`` (Eq. 3 in the paper).
    opening_kernel: int = 7
    #: Minimum connected-component area in pixels (theta).
    min_area: int = 50
    #: Write a red overlay next to every mask for quick inspection.
    save_overlay: bool = True
    #: Dilation kernel when subtracting existing parts from a bag region (Eq. 4).
    part_dilation: int = 9
    #: Overlap threshold delta for the change-hint instance-selection strategy.
    hint_overlap: float = 0.7
    #: Pushpins grid geometry for the scene-prior rule strategy.
    pushpins_rows: int = 3
    pushpins_cols: int = 5


# ---------------------------------------------------------------------------
# Top-level config
# ---------------------------------------------------------------------------
@dataclass
class CLASConfig:
    """Aggregate configuration for a full pipeline run."""

    edit: EditAPIConfig = field(default_factory=EditAPIConfig)
    judge: JudgeConfig = field(default_factory=JudgeConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    masking: MaskConfig = field(default_factory=MaskConfig)

    #: Dataset root holding ``{category}/train/good``.
    normal_root: str = "data/MVTecLOCO"
    #: Root of the generated images, ``{category}/{anomaly_type}/*.png``.
    output_root: str = "outputs/images"
    #: Root of constructed masks.
    mask_root: str = "outputs/masks"
    #: Prompt library JSON.
    prompt_library: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _apply(dc: Any, values: Dict[str, Any], skip: tuple[str, ...] = ()) -> Any:
    """Assign known scalar keys from ``values`` onto dataclass instance ``dc``.

    Nested sections (``edit``, ``judge``, ``generation``, ``masking``) are dicts,
    not scalars, and are applied by their own call; allowing ``_apply`` to write
    them would replace the dataclass with a plain dict. They are therefore
    skipped both explicitly (``skip``) and structurally (any dict value).
    """
    field_names = {f.name for f in dc.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    for key, value in values.items():
        if key in skip or isinstance(value, dict):
            continue
        if key in field_names and value is not None:
            setattr(dc, key, value)
    return dc


def load_config(path: Optional[str | Path] = None) -> CLASConfig:
    """Build a :class:`CLASConfig` from a YAML file (optional) and defaults."""
    cfg = CLASConfig()
    if path is None:
        return cfg

    import yaml  # imported lazily: only needed when a file is used

    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    _apply(cfg, raw, skip=("edit", "judge", "generation", "masking"))
    if isinstance(raw.get("edit"), dict):
        _apply(cfg.edit, raw["edit"])
    if isinstance(raw.get("judge"), dict):
        _apply(cfg.judge, raw["judge"])
    if isinstance(raw.get("generation"), dict):
        _apply(cfg.generation, raw["generation"])
    if isinstance(raw.get("masking"), dict):
        _apply(cfg.masking, raw["masking"])

    # Resolve paths relative to the config file so configs are relocatable.
    base = path.parent
    for name in ("normal_root", "output_root", "mask_root", "prompt_library"):
        value = getattr(cfg, name)
        if value and not os.path.isabs(value):
            setattr(cfg, name, str((base / value).resolve()))
    if cfg.masking.checkpoint and not os.path.isabs(cfg.masking.checkpoint):
        cfg.masking.checkpoint = str((base / cfg.masking.checkpoint).resolve())
    return cfg


def dump_config(cfg: CLASConfig) -> str:
    """Serialise a config to YAML (useful for run provenance)."""
    import yaml

    return yaml.safe_dump(cfg.to_dict(), sort_keys=False, allow_unicode=True)


__all__: List[str] = [
    "EditAPIConfig",
    "JudgeConfig",
    "GenerationConfig",
    "MaskConfig",
    "CLASConfig",
    "load_config",
    "dump_config",
]
