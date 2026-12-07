"""CLAS: Constraint-guided Logical Anomaly Synthesis.

A framework for synthesising logical anomalies with instruction-following image
editing models, screening them with a vision-language judge, and building
pixel-level masks with SAM 3.

Public entry points are exposed here for convenience::

    from clas import ClassTaxonomy, PromptLibrary, AnomalyGenerator

The heavy optional dependencies (torch / SAM 3) are imported lazily inside the
submodules that need them, so importing :mod:`clas` itself stays cheap.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .config import (  # noqa: F401
    EditAPIConfig,
    JudgeConfig,
    GenerationConfig,
    MaskConfig,
    CLASConfig,
    load_config,
)
from .taxonomy import ClassTaxonomy, CONSTRAINT_CLASSES  # noqa: F401
from .prompts.library import PromptLibrary, AnomalySpec, SceneSpec  # noqa: F401

__all__ = [
    "__version__",
    "EditAPIConfig",
    "JudgeConfig",
    "GenerationConfig",
    "MaskConfig",
    "CLASConfig",
    "load_config",
    "ClassTaxonomy",
    "CONSTRAINT_CLASSES",
    "PromptLibrary",
    "AnomalySpec",
    "SceneSpec",
]
