"""Shared pytest fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from clas.prompts.library import PromptLibrary
from clas.taxonomy import ClassTaxonomy, default_taxonomy


@pytest.fixture(scope="session")
def taxonomy() -> ClassTaxonomy:
    return default_taxonomy()


@pytest.fixture(scope="session")
def loco_library(taxonomy) -> PromptLibrary:
    return PromptLibrary.bundled("mvtec_loco", language="en", taxonomy=taxonomy)


@pytest.fixture(scope="session")
def loco_library_zh(taxonomy) -> PromptLibrary:
    return PromptLibrary.bundled("mvtec_loco", language="zh", taxonomy=taxonomy)


@pytest.fixture(scope="session")
def vidad_library(taxonomy) -> PromptLibrary:
    return PromptLibrary.bundled("vid_ad", language="en", taxonomy=taxonomy)


@pytest.fixture
def tmp_dataset(tmp_path: Path):
    """Build a miniature MVTec-style dataset with two scenes."""
    def _build(scenes=("breakfast_box", "Balls"), n_images: int = 2,
               size: tuple[int, int] = (64, 64)) -> Path:
        root = tmp_path / "dataset"
        for scene in scenes:
            good = root / scene / "train" / "good"
            good.mkdir(parents=True, exist_ok=True)
            for index in range(n_images):
                Image.fromarray(_pattern(size, index)).save(good / f"{index:03d}.png")
        return root
    return _build


def _pattern(size: tuple[int, int], seed: int) -> np.ndarray:
    """A deterministic, non-trivial image so diffs are meaningful."""
    width, height = size
    rng = np.random.default_rng(seed)
    array = rng.integers(40, 220, size=(height, width, 3), dtype=np.uint8)
    array[: height // 4, : width // 4] = 240
    return array


@pytest.fixture
def synthetic_pair(tmp_path: Path):
    """A normal/anomalous image pair plus a known ground-truth mask."""
    normal = _pattern((64, 64), 1)
    anomalous = normal.copy()
    anomalous[16:40, 16:40] = 10

    mask = np.zeros((64, 64), dtype=bool)
    mask[16:40, 16:40] = True

    normal_path = tmp_path / "normal.png"
    anom_path = tmp_path / "anomalous.png"
    mask_path = tmp_path / "mask.png"
    Image.fromarray(normal).save(normal_path)
    Image.fromarray(anomalous).save(anom_path)
    Image.fromarray((mask.astype(np.uint8)) * 255).save(mask_path)
    return {
        "normal": normal_path,
        "anomalous": anom_path,
        "mask": mask_path,
        "normal_array": normal,
        "anomalous_array": anomalous,
        "mask_array": mask,
    }


@pytest.fixture
def records_file(tmp_path: Path):
    """A small metadata JSONL file covering two datasets and constraints."""
    rows = [
        {"dataset": "LOCO", "scene": "breakfast_box", "category": "breakfast_box",
         "anomaly_type": "almonds_missing", "constraint": "Quantity",
         "passed": True, "attempts": 1,
         "judge": {"pass": True, "target_anomaly_present": True,
                   "change_visible": True, "non_target_parts_preserved": True,
                   "wrong_object_changed": False, "extra_unrelated_change": False}},
        {"dataset": "LOCO", "scene": "breakfast_box", "category": "breakfast_box",
         "anomaly_type": "banana_slices_misplaced", "constraint": "Placement",
         "passed": False, "attempts": 3,
         "judge": {"pass": False, "target_anomaly_present": False,
                   "change_visible": True, "non_target_parts_preserved": True,
                   "wrong_object_changed": False, "extra_unrelated_change": False}},
        {"dataset": "VID-AD", "scene": "Balls", "category": "Balls",
         "anomaly_type": "Mix", "constraint": "Mixed",
         "passed": True, "attempts": 2,
         "judge": {"pass": True, "target_anomaly_present": True,
                   "change_visible": True, "non_target_parts_preserved": False,
                   "wrong_object_changed": False, "extra_unrelated_change": False}},
    ]
    path = tmp_path / "metadata.jsonl"
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    return path
