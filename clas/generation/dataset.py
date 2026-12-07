"""Dataset layout helpers.

CLAS expects the standard MVTec-style layout::

    <root>/<task_dir>/train/good/*.png

``task_dir`` is a category for MVTec LOCO AD (``breakfast_box``, ...) and a
scene for VID-AD, optionally with a capture-condition suffix
(``Balls_Low-light_CD``). The helpers here resolve which directories a run
should touch and map a task directory back to its base scene, which is what the
prompt library is keyed on.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

from ..utils.image import IMG_EXTS, list_images

#: Capture-condition suffixes used by VID-AD. Longest first so that the split is
#: unambiguous.
CONDITION_SUFFIXES: tuple[str, ...] = (
    "_Cable_BG",
    "_Mesh_BG",
    "_Low-light_CD",
    "_Blurry_CD",
)


def split_condition(task_dir: str) -> tuple[str, str]:
    """Split ``Balls_Low-light_CD`` into ``("Balls", "_Low-light_CD")``."""
    for suffix in CONDITION_SUFFIXES:
        if task_dir.endswith(suffix):
            return task_dir[: -len(suffix)], suffix
    return task_dir, ""


def base_scene(task_dir: str) -> str:
    """``Balls_Low-light_CD`` -> ``Balls``; plain names pass through."""
    return split_condition(task_dir)[0]


@dataclass
class TaskDir:
    """One dataset directory to process."""

    name: str            # directory name, e.g. "Balls_Low-light_CD"
    scene: str           # base scene, e.g. "Balls"
    condition: str       # suffix, e.g. "_Low-light_CD" ("" for none)
    root: Path

    @property
    def good_dir(self) -> Path:
        return self.root / self.name / "train" / "good"

    def images(self) -> List[Path]:
        return list_images(self.good_dir, exts=IMG_EXTS)

    def __str__(self) -> str:  # pragma: no cover - display only
        return self.name


def discover_task_dirs(
    root: str | Path,
    *,
    scenes: Optional[Sequence[str]] = None,
    conditions: str = "all",
) -> List[TaskDir]:
    """Enumerate task directories that contain ``train/good``.

    Parameters
    ----------
    root:
        Dataset root.
    scenes:
        Base scene names to keep; ``None`` keeps everything.
    conditions:
        ``"all"`` (default) keeps every capture condition, ``""`` keeps only
        unsuffixed directories, and any other value is used as an exact suffix
        filter (``"_Low-light_CD"``).
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {root}")

    wanted = set(scenes) if scenes else None
    found: List[TaskDir] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        if not (child / "train" / "good").is_dir():
            continue
        scene, condition = split_condition(child.name)
        if wanted is not None and scene not in wanted:
            continue
        if conditions != "all" and condition != conditions:
            continue
        found.append(TaskDir(name=child.name, scene=scene,
                             condition=condition, root=root))
    return found


def list_anomaly_types(directory: str | Path) -> List[str]:
    """Sub-directories of ``directory`` holding generated samples."""
    directory = Path(directory)
    if not directory.is_dir():
        return []
    return sorted(p.name for p in directory.iterdir() if p.is_dir())


__all__ = [
    "CONDITION_SUFFIXES",
    "split_condition",
    "base_scene",
    "TaskDir",
    "discover_task_dirs",
    "list_anomaly_types",
]
