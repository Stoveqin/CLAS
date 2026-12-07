"""Prompt library: scenes, anomaly types and the templates used to edit them.

A prompt library is a JSON document with one entry per scene::

    {
      "<scene>": {
        "normal_desc": "...",          # objective description of the normal state
        "types": [
          {
            "type": "<anomaly type>",  # also used as the output directory name
            "anomaly_desc": "...",     # objective description of the anomalous state
            "prompts": ["...", "..."]  # editing instructions sent to the editor
          }
        ]
      }
    }

Two descriptions are stored per anomaly type because the quality judge needs an
*objective statement of the anomalous scene* rather than an instruction:
``anomaly_desc`` is what the judge is asked to verify, ``prompts`` is what the
editing model is asked to do. Mixing the two up is the most common source of
confusing judge verdicts.

Templates may contain ``{color}`` and ``{count}`` placeholders. They are filled
at sampling time so that a small library still yields a diverse dataset.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence

DATA_DIR = Path(__file__).with_name("data")

#: Placeholder values per language. Extend freely.
SLOT_VALUES: Dict[str, Dict[str, Sequence[str]]] = {
    "en": {
        "color": ("red", "blue", "yellow", "green", "black", "white", "orange"),
        "count": ("one", "two", "three"),
    },
    "zh": {
        "color": ("红", "蓝", "黄", "绿", "黑", "白", "橙"),
        "count": ("一", "两", "三"),
    },
}

_SLOT_RE = re.compile(r"\{(\w+)\}")


@dataclass
class AnomalySpec:
    """One anomaly type of one scene."""

    type: str
    anomaly_desc: str = ""
    prompts: List[str] = field(default_factory=list)
    #: Optional constraint family; filled from the taxonomy when available.
    constraint: Optional[str] = None
    #: Original (possibly non-English) type name, kept for traceability.
    type_zh: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.type:
            raise ValueError("AnomalySpec.type must be a non-empty string")
        self.prompts = [p for p in self.prompts if isinstance(p, str) and p.strip()]

    def render(self, rng: Optional[random.Random] = None,
               language: str = "en") -> str:
        """Pick one template at random and fill its placeholders."""
        if not self.prompts:
            raise ValueError(f"Anomaly type {self.type!r} has no prompts")
        rng = rng or random
        return render_slots(rng.choice(self.prompts), language=language, rng=rng)

    def to_dict(self) -> Dict[str, object]:
        out: Dict[str, object] = {
            "type": self.type,
            "anomaly_desc": self.anomaly_desc,
            "prompts": list(self.prompts),
        }
        if self.constraint:
            out["constraint"] = self.constraint
        if self.type_zh and self.type_zh != self.type:
            out["type_zh"] = self.type_zh
        return out


@dataclass
class SceneSpec:
    """One scene/category, e.g. ``breakfast_box`` or ``Balls``."""

    name: str
    dataset: str = ""
    normal_desc: str = ""
    anomalies: Dict[str, AnomalySpec] = field(default_factory=dict)

    def get(self, anomaly_type: str) -> AnomalySpec:
        try:
            return self.anomalies[anomaly_type]
        except KeyError:
            raise KeyError(
                f"Scene {self.name!r} has no anomaly type {anomaly_type!r}; "
                f"available: {sorted(self.anomalies)}"
            ) from None

    def types(self) -> List[str]:
        return list(self.anomalies)

    def __len__(self) -> int:
        return len(self.anomalies)


def render_slots(template: str, language: str = "en",
                 rng: Optional[random.Random] = None) -> str:
    """Replace ``{color}`` / ``{count}`` placeholders; leave unknown slots alone."""
    rng = rng or random
    values = SLOT_VALUES.get(language, SLOT_VALUES["en"])

    def _replace(match: re.Match[str]) -> str:
        name = match.group(1)
        options = values.get(name)
        return rng.choice(options) if options else match.group(0)

    return _SLOT_RE.sub(_replace, template)


class PromptLibrary:
    """A collection of :class:`SceneSpec` objects loaded from JSON."""

    def __init__(self, scenes: Dict[str, SceneSpec], dataset: str = "",
                 language: str = "en") -> None:
        self.scenes = scenes
        self.dataset = dataset
        self.language = language

    # -- loading -----------------------------------------------------------
    @classmethod
    def from_file(
        cls,
        path: str | Path,
        dataset: Optional[str] = None,
        language: str = "en",
        taxonomy: object | None = None,
    ) -> "PromptLibrary":
        path = Path(path)
        with path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        dataset = dataset or raw.get("_dataset", path.stem)
        return cls.from_dict(raw, dataset=dataset, language=language,
                             taxonomy=taxonomy)

    @classmethod
    def from_dict(cls, raw: Dict[str, object], dataset: str = "",
                  language: str = "en", taxonomy: object | None = None) -> "PromptLibrary":
        scenes: Dict[str, SceneSpec] = {}
        for name, conf in raw.items():
            if name.startswith("_") or not isinstance(conf, dict):
                continue
            scene = SceneSpec(
                name=name,
                dataset=dataset,
                normal_desc=str(conf.get("normal_desc", "")),
            )
            for entry in conf.get("types", []) or []:
                if not isinstance(entry, dict) or not entry.get("type"):
                    continue
                spec = AnomalySpec(
                    type=str(entry["type"]),
                    anomaly_desc=str(entry.get("anomaly_desc", "")),
                    prompts=list(entry.get("prompts", []) or []),
                    type_zh=entry.get("type_zh"),
                )
                if taxonomy is not None:
                    try:
                        spec.constraint = taxonomy.of(dataset, name, spec.type)  # type: ignore[attr-defined]
                    except KeyError:
                        spec.constraint = entry.get("constraint")
                else:
                    spec.constraint = entry.get("constraint")
                scene.anomalies[spec.type] = spec
            scenes[name] = scene
        return cls(scenes, dataset=dataset, language=language)

    # -- access ------------------------------------------------------------
    def __contains__(self, scene: str) -> bool:
        return scene in self.scenes

    def __iter__(self) -> Iterator[SceneSpec]:
        return iter(self.scenes.values())

    def __len__(self) -> int:
        return len(self.scenes)

    def scene(self, name: str) -> SceneSpec:
        try:
            return self.scenes[name]
        except KeyError:
            raise KeyError(
                f"Unknown scene {name!r}; available: {sorted(self.scenes)}"
            ) from None

    def normal_desc(self, scene: str) -> str:
        return self.scene(scene).normal_desc

    def types(self, scene: str) -> List[str]:
        return self.scene(scene).types()

    def spec(self, scene: str, anomaly_type: str) -> AnomalySpec:
        return self.scene(scene).get(anomaly_type)

    def sample_prompt(self, scene: str, anomaly_type: str,
                      rng: Optional[random.Random] = None) -> str:
        return self.spec(scene, anomaly_type).render(rng=rng, language=self.language)

    def sample_types(self, scene: str, n: int,
                     rng: Optional[random.Random] = None) -> List[str]:
        """Draw ``n`` anomaly types, cycling through a shuffled order."""
        rng = rng or random
        order = self.types(scene)
        if not order:
            return []
        pool = order[:]
        rng.shuffle(pool)
        return [pool[i % len(pool)] for i in range(n)]

    # -- serialisation -----------------------------------------------------
    def to_dict(self) -> Dict[str, object]:
        out: Dict[str, object] = {
            "_dataset": self.dataset,
            "_language": self.language,
        }
        for name, scene in self.scenes.items():
            out[name] = {
                "normal_desc": scene.normal_desc,
                "types": [spec.to_dict() for spec in scene.anomalies.values()],
            }
        return out

    def to_file(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, ensure_ascii=False, indent=2)

    # -- bundled libraries -------------------------------------------------
    @classmethod
    def bundled(cls, name: str, language: str = "en",
                taxonomy: object | None = None) -> "PromptLibrary":
        """Load one of the libraries shipped with the package.

        ``name`` is ``"mvtec_loco"`` or ``"vid_ad"``. English translations live
        in ``<name>.en.json``, the original Chinese prompts in
        ``<name>.zh.json``.
        """
        filename = f"{name}.{language}.json"
        path = DATA_DIR / filename
        if not path.exists():
            raise FileNotFoundError(
                f"Bundled prompt library {filename!r} not found in {DATA_DIR}"
            )
        dataset = "LOCO" if name == "mvtec_loco" else "VID-AD"
        return cls.from_file(path, dataset=dataset, language=language,
                             taxonomy=taxonomy)


__all__ = [
    "SLOT_VALUES",
    "AnomalySpec",
    "SceneSpec",
    "PromptLibrary",
    "render_slots",
    "DATA_DIR",
]
