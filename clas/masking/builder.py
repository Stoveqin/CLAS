"""Mask construction driver.

Ties the segmentation backend, the change hint and the four strategies together
and writes one mask (plus an overlay) per generated sample.

The driver is deliberately record-driven: it walks ``metadata.jsonl`` produced by
the generation stage, so masks always line up with the exact image that was
accepted. Matching an edit back to its source normal image uses the numeric
prefix of the filename, which both MVTec and VID-AD use (``011_v3.png`` derives
from ``011.png``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from PIL import Image

from ..config import CLASConfig
from ..generation.dataset import split_condition
from ..utils.image import (
    find_reference,
    load_rgb,
    numeric_prefix,
    save_mask,
    save_overlay,
    same_size,
)
from ..utils.io import append_jsonl, ensure_dir, load_jsonl, safe_name
from ..utils.log import error, info, warn
from .backends import Segmenter, build_segmenter
from .change_hint import profile_for
from .postprocess import clean
from .prior_rules import (
    between_connectors,
    cable_break,
    compartment_ratio,
    compartment_solid,
    connector_area_selected,
    connector_asymmetry,
    connector_missing,
    cookies_relation,
    extra_object,
    whole_assembly,
)
from .rules import find_rule
from .strategies import (
    StrategyContext,
    instance_selection,
    position_union,
    symmetric_difference,
)

_STRATEGY_MAP_PATH = Path(__file__).with_name("data") / "strategy_map.json"


def load_strategy_map(path: Optional[str | Path] = None) -> Dict[str, object]:
    with Path(path or _STRATEGY_MAP_PATH).open("r", encoding="utf-8") as handle:
        return json.load(handle)


#: Concrete SRS rules addressable by name from the strategy map.
SRS_RULES = {
    "compartment_ratio": compartment_ratio,
    "compartment_solid": compartment_solid,
    "extra_object": extra_object,
    "between_connectors": between_connectors,
    "whole_assembly": whole_assembly,
    "connector_asymmetry": connector_asymmetry,
    "connector_missing": connector_missing,
    "connector_area_selected": connector_area_selected,
    "cable_break": cable_break,
    "cookies_relation": cookies_relation,
}


@dataclass
class MaskRecord:
    """One constructed mask and the rule that produced it."""

    dataset: str
    scene: str
    task_dir: str
    anomaly_type: str
    constraint: Optional[str]
    source: str
    image: str
    mask: str
    strategy: str
    prompts: Sequence[str] = field(default_factory=tuple)
    rule: Optional[str] = None
    area: int = 0
    covered: float = 0.0
    empty: bool = False

    def to_dict(self) -> Dict[str, object]:
        return {
            "dataset": self.dataset,
            "scene": self.scene,
            "task_dir": self.task_dir,
            "anomaly_type": self.anomaly_type,
            "constraint": self.constraint,
            "source": self.source,
            "image": self.image,
            "mask": self.mask,
            "strategy": self.strategy,
            "prompts": list(self.prompts),
            "rule": self.rule,
            "area": self.area,
            "covered": round(self.covered, 5),
            "empty": self.empty,
        }


class MaskBuilder:
    """Constructs pixel-level masks for generated samples."""

    def __init__(
        self,
        config: CLASConfig,
        segmenter: Optional[Segmenter] = None,
        *,
        strategy_map: Optional[Dict[str, object]] = None,
        enhance_for_sam: bool = True,
    ) -> None:
        self.config = config
        self.segmenter = segmenter or build_segmenter(
            config.masking, enhance=enhance_for_sam
        )
        self.strategy_map = strategy_map or load_strategy_map()
        self._normal_cache: Dict[tuple[str, str], np.ndarray] = {}

    # -- lookup ------------------------------------------------------------
    def strategy_for(self, dataset: str, scene: str,
                     anomaly_type: str) -> Dict[str, object]:
        datasets = self.strategy_map.get("datasets", {})
        table = datasets.get(dataset, {}).get(scene, {})  # type: ignore[union-attr]
        entry = table.get(anomaly_type)
        if entry is None and dataset == "VID-AD" and anomaly_type == "Mix":
            entry = {"strategy": "CIS", "objects": []}
        if entry is None:
            raise KeyError(
                f"No mask strategy for {dataset}/{scene}/{anomaly_type}; "
                f"add it to clas/masking/data/strategy_map.json"
            )
        return entry  # type: ignore[return-value]

    # -- construction ------------------------------------------------------
    def build_one(
        self,
        source_path: str | Path,
        image_path: str | Path,
        *,
        dataset: str,
        scene: str,
        anomaly_type: str,
        constraint: Optional[str] = None,
        task_dir: str = "",
        out_dir: Optional[str | Path] = None,
        condition: str = "",
    ) -> np.ndarray:
        """Construct the mask for one generated image."""
        normal = load_rgb(source_path)
        generated = load_rgb(image_path)
        entry = self.strategy_for(dataset, scene, anomaly_type)
        strategy = str(entry.get("strategy", "OBJ")).upper()
        objects = list(entry.get("objects", []) or [])
        rule_name = entry.get("rule")

        # Always work in the generated image's coordinate frame.
        width, height = generated.size
        if normal.size != generated.size:
            normal = normal.resize((width, height), Image.BICUBIC)

        context = StrategyContext(
            normal=normal,
            generated=generated,
            prompts=objects,
            segmenter=self.segmenter,
            opening_kernel=self.config.masking.opening_kernel,
            min_area=self.config.masking.min_area,
            part_dilation=self.config.masking.part_dilation,
            hint_overlap=self.config.masking.hint_overlap,
            hint_config=profile_for(condition),
            cache=self._cache_for(source_path),
        )

        mask, used_rule = self._dispatch(strategy, rule_name, scene, anomaly_type,
                                         context, objects)
        mask = same_size(mask, width, height)

        if out_dir is not None:
            out_dir = Path(out_dir)
            ensure_dir(out_dir)
            stem = Path(image_path).stem
            save_mask(mask, out_dir / f"{stem}_mask.png")
            if self.config.masking.save_overlay:
                save_overlay(generated, mask, out_dir / f"{stem}_overlay.png")

        return mask

    def _dispatch(self, strategy: str, rule_name: Optional[str], scene: str,
                  anomaly_type: str, context: StrategyContext,
                  objects: Sequence[str]):
        # 1. A named concrete rule always wins.
        if rule_name and rule_name in SRS_RULES:
            return SRS_RULES[rule_name](context), rule_name

        # 2. A registered scene rule for this exact type. The label reports the
        #    concrete function, not just "SRS", so a debug log or a mask record
        #    says which prior actually ran.
        rule = find_rule(scene, anomaly_type)
        if rule is not None and strategy == "SRS" and rule_name is None:
            name = getattr(rule.fn, "__name__", "scene_rule")
            return rule.fn(context), name.lstrip("_")

        # 3. The four generic strategies.
        if strategy == "SDS":
            return symmetric_difference(context), "symmetric_difference"
        if strategy == "PUS":
            return position_union(context), "position_union"
        if strategy == "CIS":
            return instance_selection(context), "instance_selection"
        if strategy == "OBJ":
            mask = context.phi(context.normal, cache_key="normal")
            return context.clean(mask), "object_union"
        if strategy == "SRS":
            warn(f"no SRS rule for {scene}/{anomaly_type}; falling back to OBJ")
            mask = context.phi(context.normal, cache_key="normal")
            return context.clean(mask), "object_union(fallback)"

        raise ValueError(f"Unknown mask strategy {strategy!r}")

    def _cache_for(self, source_path: str | Path) -> Dict[tuple[str, str], np.ndarray]:
        key = str(source_path)
        # A tiny per-source cache: normal-image segmentations are reused across
        # every variant generated from the same source.
        bucket = self._normal_cache.get(key)  # type: ignore[assignment]
        if bucket is None:
            bucket = {}
            self._normal_cache[key] = bucket  # type: ignore[assignment]
        return bucket  # type: ignore[return-value]

    def clear_cache(self) -> None:
        self._normal_cache.clear()

    # -- batch -------------------------------------------------------------
    def build_from_metadata(
        self,
        metadata_path: str | Path,
        *,
        normal_root: Optional[str | Path] = None,
        out_root: Optional[str | Path] = None,
        max_images: Optional[int] = None,
        only_passed: bool = False,
        condition: str = "",
    ) -> List[MaskRecord]:
        """Construct masks for every record in a ``metadata.jsonl``.

        ``condition`` overrides the capture-condition suffix used to pick the
        change-hint profile. When it is left empty the suffix is read off the
        record's ``task_dir``, so a VID-AD run needs no per-condition pass.
        """
        metadata_path = Path(metadata_path)
        records = load_jsonl(metadata_path)
        if not records:
            warn(f"no records in {metadata_path}")
            return []

        normal_root = Path(normal_root or self.config.normal_root)
        out_root = Path(out_root or self.config.mask_root)
        produced: List[MaskRecord] = []

        for index, record in enumerate(records, start=1):
            if only_passed and not record.get("passed", True):
                continue
            image_path = Path(record["output"])
            if not image_path.exists():
                warn(f"missing generated image: {image_path}")
                continue

            scene = record["scene"]
            task_dir = record.get("task_dir", scene)
            dataset = record.get("dataset", "")
            anomaly_type = record.get("anomaly_type", "")
            record_condition = condition or split_condition(task_dir)[1]

            source_path = Path(record["source"]) if record.get("source") else None
            if source_path is None or not source_path.exists():
                source_path = self._resolve_source(normal_root, task_dir,
                                                   image_path.stem)
            if source_path is None or not Path(source_path).exists():
                error(f"cannot resolve source normal image for {image_path.name}")
                continue

            out_dir = out_root / safe_name(task_dir) / safe_name(anomaly_type)
            try:
                mask = self.build_one(
                    source_path, image_path,
                    dataset=dataset, scene=scene,
                    anomaly_type=anomaly_type,
                    constraint=record.get("constraint"),
                    task_dir=task_dir, out_dir=out_dir, condition=record_condition,
                )
            except Exception as exc:  # noqa: BLE001 - one bad sample must not stop a run
                error(f"{task_dir}/{anomaly_type}/{image_path.name}: {exc}")
                continue

            image_area = int(mask.shape[0] * mask.shape[1])
            produced_record = MaskRecord(
                dataset=dataset, scene=scene, task_dir=task_dir,
                anomaly_type=anomaly_type, constraint=record.get("constraint"),
                source=str(source_path), image=str(image_path),
                mask=str(out_dir / f"{image_path.stem}_mask.png"),
                strategy=str(self.strategy_for(dataset, scene, anomaly_type)
                             .get("strategy", "OBJ")),
                prompts=tuple(self.strategy_for(dataset, scene, anomaly_type)
                              .get("objects", []) or ()),
                rule=str(self.strategy_for(dataset, scene, anomaly_type)
                         .get("rule") or ""),
                area=int(mask.sum()),
                covered=float(mask.sum()) / max(1, image_area),
                empty=not bool(mask.any()),
            )
            produced.append(produced_record)
            info(f"[{index}/{len(records)}] {task_dir}/{anomaly_type}/"
                 f"{image_path.name} area={produced_record.area}")

            if max_images is not None and len(produced) >= max_images:
                break

        if produced:
            manifest = out_root / "masks.jsonl"
            for item in produced:
                append_jsonl(manifest, item.to_dict())
        return produced

    @staticmethod
    def _resolve_source(normal_root: Path, task_dir: str,
                        stem: str) -> Optional[Path]:
        prefix = numeric_prefix(stem)
        good = Path(normal_root) / task_dir / "train" / "good"
        return find_reference(good, prefix) if prefix else None


__all__ = [
    "SRS_RULES",
    "MaskRecord",
    "MaskBuilder",
    "load_strategy_map",
    "clean",
]
