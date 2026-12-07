"""The seven-class logical constraint taxonomy.

CLAS partitions logical anomalies into seven constraint families that cover
both discrete attributes (what object, how many) and continuous ones (how long,
what colour)::

    Quantity, Placement, Category, Order, Relation, Length, Color

The taxonomy is the interface between prompt design, mask construction and
evaluation: every anomaly type in a prompt library is mapped to exactly one
family, and the mask strategy as well as the per-class fidelity table are keyed
by it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

#: The seven constraint families, in the canonical order used in the paper.
CONSTRAINT_CLASSES: tuple[str, ...] = (
    "Quantity",
    "Placement",
    "Category",
    "Order",
    "Relation",
    "Length",
    "Color",
)

#: Compound violations (VID-AD ``Mix``) break two constraints at once.
MIXED_CLASS = "Mixed"

_TABLE_PATH = Path(__file__).with_name("prompts") / "data" / "constraint_map.json"


@dataclass(frozen=True)
class TaxonomyEntry:
    dataset: str
    scene: str
    anomaly_type: str
    constraint: str


class ClassTaxonomy:
    """Maps ``(dataset, scene, anomaly_type)`` to a constraint family.

    The mapping is data-driven so that new scenes can be added without touching
    code. It is loaded from ``clas/prompts/data/constraint_map.json``; entries
    added with :meth:`register` take precedence over the file.
    """

    def __init__(self, entries: Optional[Iterable[TaxonomyEntry]] = None) -> None:
        self._map: Dict[str, str] = {}
        self._entries: List[TaxonomyEntry] = []
        if entries:
            for entry in entries:
                self.register(entry)

    # -- construction ------------------------------------------------------
    @classmethod
    def from_file(cls, path: Optional[str | Path] = None) -> "ClassTaxonomy":
        path = Path(path) if path else _TABLE_PATH
        with path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        taxonomy = cls()
        for dataset, scenes in raw.get("mapping", {}).items():
            for scene, types in scenes.items():
                for anomaly_type, constraint in types.items():
                    taxonomy.register(
                        TaxonomyEntry(dataset, scene, anomaly_type, constraint)
                    )
        return taxonomy

    # -- registration ------------------------------------------------------
    def register(self, entry: TaxonomyEntry) -> None:
        if entry.constraint not in CONSTRAINT_CLASSES and entry.constraint != MIXED_CLASS:
            raise ValueError(
                f"Unknown constraint {entry.constraint!r}; expected one of "
                f"{CONSTRAINT_CLASSES + (MIXED_CLASS,)}"
            )
        self._map[self._key(entry.dataset, entry.scene, entry.anomaly_type)] = entry.constraint
        self._entries.append(entry)

    # -- lookup ------------------------------------------------------------
    @staticmethod
    def _key(dataset: str, scene: str, anomaly_type: str) -> str:
        return f"{dataset}|{scene}|{anomaly_type}"

    def lookup(
        self,
        dataset: str,
        scene: str,
        anomaly_type: str,
        default: Optional[str] = None,
    ) -> Optional[str]:
        """Return the constraint family for one anomaly type.

        Falls back to a scene-level wildcard (``dataset|scene|*``) and finally to
        ``default``. Returns ``None`` when nothing matches and no default is set.
        """
        constraint = self._map.get(self._key(dataset, scene, anomaly_type))
        if constraint is None:
            constraint = self._map.get(self._key(dataset, scene, "*"))
        return constraint if constraint is not None else default

    def of(self, dataset: str, scene: str, anomaly_type: str) -> str:
        """Like :meth:`lookup` but raises when the type is unmapped."""
        constraint = self.lookup(dataset, scene, anomaly_type)
        if constraint is None:
            raise KeyError(
                f"No constraint mapping for {dataset}/{scene}/{anomaly_type}. "
                f"Add it to constraint_map.json or call ClassTaxonomy.register()."
            )
        return constraint

    # -- introspection -----------------------------------------------------
    def entries(self) -> List[TaxonomyEntry]:
        return list(self._entries)

    def counts(self) -> Dict[str, int]:
        counts = {name: 0 for name in CONSTRAINT_CLASSES + (MIXED_CLASS,)}
        for constraint in self._map.values():
            counts[constraint] = counts.get(constraint, 0) + 1
        return counts

    def __len__(self) -> int:
        return len(self._map)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"ClassTaxonomy(entries={len(self._map)})"


#: Shared default instance, loaded lazily on first use.
_DEFAULT: Optional[ClassTaxonomy] = None


def default_taxonomy() -> ClassTaxonomy:
    """Return a process-wide shared taxonomy loaded from the bundled table."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = ClassTaxonomy.from_file()
    return _DEFAULT


__all__ = [
    "CONSTRAINT_CLASSES",
    "MIXED_CLASS",
    "TaxonomyEntry",
    "ClassTaxonomy",
    "default_taxonomy",
]
