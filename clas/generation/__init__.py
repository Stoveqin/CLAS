"""Image generation: dataset discovery, editing client and generators."""

from .dataset import (  # noqa: F401
    CONDITION_SUFFIXES,
    TaskDir,
    base_scene,
    discover_task_dirs,
    list_anomaly_types,
    split_condition,
)
from .editor import EditResult, InstructionEditor  # noqa: F401
from .anomaly import RECORD_VERSION, AnomalyGenerator, SampleRecord  # noqa: F401
from .normal import NormalGenerator  # noqa: F401
from .prompts import build_normal_prompt, variation_hints  # noqa: F401

__all__ = [
    "CONDITION_SUFFIXES",
    "TaskDir",
    "base_scene",
    "discover_task_dirs",
    "list_anomaly_types",
    "split_condition",
    "EditResult",
    "InstructionEditor",
    "RECORD_VERSION",
    "AnomalyGenerator",
    "SampleRecord",
    "NormalGenerator",
    "build_normal_prompt",
    "variation_hints",
]
