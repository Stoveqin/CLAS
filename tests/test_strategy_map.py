"""Every anomaly type must resolve to a real, runnable mask strategy.

The point of this file is to catch the failure mode that is invisible in a
code review: a type whose strategy entry names a rule that does not exist, or a
mapping that silently degrades to the object-union fallback. Either would
produce a plausible-looking mask that is the wrong annotation, and the numbers
would be wrong without anything crashing.

It also pins the *distribution* of strategies, so that a change which quietly
moves types to a generic rule shows up as a failing test rather than as a shift
in a table nobody re-reads.
"""

from __future__ import annotations

import json

import pytest

from clas.masking.builder import SRS_RULES, load_strategy_map
from clas.masking.rules import find_rule
from clas.prompts.library import PromptLibrary
from clas.taxonomy import default_taxonomy

#: Strategies named in the paper.
PAPER_STRATEGIES = {"SRS", "SDS", "PUS", "CIS"}
#: The full set the code accepts (``OBJ`` is the degenerate segmentation union).
ALL_STRATEGIES = PAPER_STRATEGIES | {"OBJ"}

#: Expected number of anomaly types per strategy, for the bundled libraries.
EXPECTED_DISTRIBUTION = {
    "LOCO": {"SDS": 5, "PUS": 8, "CIS": 0, "SRS": 25, "OBJ": 13},
    "VID-AD": {"SDS": 0, "PUS": 0, "CIS": 29, "SRS": 1, "OBJ": 0},
}


def _entries(dataset: str):
    """Yield ``(scene, anomaly_type, entry)`` for one dataset's strategy map."""
    table = load_strategy_map()["datasets"][dataset]
    for scene, types in table.items():
        for anomaly_type, entry in types.items():
            yield scene, anomaly_type, entry


def _library(dataset: str) -> PromptLibrary:
    name = "mvtec_loco" if dataset == "LOCO" else "vid_ad"
    return PromptLibrary.bundled(name, taxonomy=default_taxonomy())


@pytest.mark.parametrize("dataset", ["LOCO", "VID-AD"])
def test_every_anomaly_type_has_a_strategy(dataset):
    library = _library(dataset)
    mapped = {f"{scene}|{anomaly}" for scene, anomaly, _ in _entries(dataset)}
    missing = [
        f"{scene.name}|{spec.type}"
        for scene in library
        for spec in scene.anomalies.values()
        if f"{scene.name}|{spec.type}" not in mapped
    ]
    assert not missing, f"{dataset} types without a mask strategy: {missing}"


@pytest.mark.parametrize("dataset", ["LOCO", "VID-AD"])
def test_no_strategy_entry_is_orphaned(dataset):
    """A mapping for a type that no longer exists is dead configuration."""
    library = _library(dataset)
    known = {f"{scene.name}|{spec.type}"
             for scene in library for spec in scene.anomalies.values()}
    orphaned = [f"{scene}|{anomaly}" for scene, anomaly, _ in _entries(dataset)
                if f"{scene}|{anomaly}" not in known]
    assert not orphaned, f"{dataset} strategy entries for unknown types: {orphaned}"


@pytest.mark.parametrize("dataset", ["LOCO", "VID-AD"])
def test_every_strategy_name_is_known(dataset):
    for scene, anomaly, entry in _entries(dataset):
        strategy = entry.get("strategy", "").upper()
        assert strategy in ALL_STRATEGIES, (
            f"{dataset}/{scene}/{anomaly} names unknown strategy {strategy!r}"
        )


@pytest.mark.parametrize("dataset", ["LOCO", "VID-AD"])
def test_every_srs_entry_resolves_to_a_rule(dataset):
    """An ``SRS`` entry must name a real rule, or be covered by the registry."""
    for scene, anomaly, entry in _entries(dataset):
        if entry.get("strategy", "").upper() != "SRS":
            continue
        rule_name = entry.get("rule")
        if rule_name:
            assert rule_name in SRS_RULES, (
                f"{dataset}/{scene}/{anomaly} names rule {rule_name!r}, "
                f"which is not in SRS_RULES ({sorted(SRS_RULES)})"
            )
        else:
            assert find_rule(scene, anomaly) is not None, (
                f"{dataset}/{scene}/{anomaly} is SRS but has neither an explicit "
                f"rule name nor a registry entry, so it would fall back to OBJ"
            )


@pytest.mark.parametrize("dataset", ["LOCO", "VID-AD"])
def test_every_entry_lists_its_sam3_prompts(dataset):
    """A non-SRS rule needs prompts; an SRS rule may derive them itself."""
    for scene, anomaly, entry in _entries(dataset):
        strategy = entry.get("strategy", "").upper()
        objects = entry.get("objects", [])
        if strategy == "SRS" and entry.get("rule"):
            continue  # the rule carries its own prompt vocabulary
        assert objects, f"{dataset}/{scene}/{anomaly} ({strategy}) lists no objects"


def test_all_four_paper_strategies_are_actually_used():
    """Each strategy must have at least one type, or it is untested in practice."""
    counts = {name: 0 for name in PAPER_STRATEGIES}
    for dataset in ("LOCO", "VID-AD"):
        for _scene, _anomaly, entry in _entries(dataset):
            strategy = entry.get("strategy", "").upper()
            if strategy in counts:
                counts[strategy] += 1
    unused = [name for name, count in counts.items() if count == 0]
    assert not unused, f"strategies declared but never assigned: {unused}"


@pytest.mark.parametrize("dataset", ["LOCO", "VID-AD"])
def test_strategy_distribution_matches_the_documented_tables(dataset):
    counts = {name: 0 for name in ALL_STRATEGIES}
    for _scene, _anomaly, entry in _entries(dataset):
        counts[entry.get("strategy", "").upper()] += 1
    expected = EXPECTED_DISTRIBUTION[dataset]
    assert counts == expected, (
        f"{dataset} strategy distribution changed: {counts} != {expected}. "
        f"If the change is intentional, update EXPECTED_DISTRIBUTION and the "
        f"table in docs/masking.md together."
    )


def test_screw_too_short_uses_a_difference_not_an_object_union():
    """Regression: this type must label only the missing part of the screw.

    Composing an object union labels the whole screw, including the part that is
    still there after the edit, which is the wrong annotation for a length
    anomaly.
    """
    entry = load_strategy_map()["datasets"]["LOCO"]["screw_bag"]["screw_too_short"]
    assert entry["strategy"] == "SDS"


def test_vidad_uses_instance_selection_under_hard_capture():
    """Regression: under low light a plain object union picks up everything.

    Every VID-AD type except the Cookies relation anomaly must anchor on the
    change hint, because the capture conditions make plain segmentation
    unreliable.
    """
    table = load_strategy_map()["datasets"]["VID-AD"]
    odd_ones = []
    for scene, types in table.items():
        for anomaly_type, entry in types.items():
            if scene == "Cookies" and anomaly_type == "Relation":
                assert entry["strategy"] == "SRS"
                assert entry["rule"] == "cookies_relation"
                continue
            if entry["strategy"] != "CIS":
                odd_ones.append(f"{scene}/{anomaly_type}={entry['strategy']}")
    assert not odd_ones, f"VID-AD types not using CIS: {odd_ones}"


def test_cookies_relation_rule_labels_every_cookie():
    """A pairing error moves nothing, so every cookie may be the wrong one."""
    from PIL import Image

    import numpy as np

    from clas.masking.backends import ConstantSegmenter
    from clas.masking.prior_rules import cookies_relation
    from clas.masking.strategies import StrategyContext

    image = Image.fromarray(np.full((64, 64, 3), 40, dtype=np.uint8))
    context = StrategyContext(
        normal=image, generated=image, prompts=[],
        segmenter=ConstantSegmenter({"cookie": (8, 8, 24, 24),
                                     "black cookie": (40, 40, 56, 56)}),
        min_area=10,
    )
    mask = cookies_relation(context)
    assert mask[16, 16], "the first cookie must be labelled"
    assert mask[48, 48], "the second cookie must be labelled"


# ---------------------------------------------------------------------------
# Dispatch: the mapping must reach the intended function, not a fallback
# ---------------------------------------------------------------------------
class _TwoStateSegmenter:
    """Segments differently depending on whether the image is the source or edit.

    A static stub cannot exercise SDS (same box on both sides gives an empty
    XOR), so the dispatch tests need a segmenter that actually reacts to the
    image. Images whose top-left pixel is bright are treated as the source.
    """

    def __init__(self, normal_boxes, edited_boxes):
        self.normal_boxes = normal_boxes
        self.edited_boxes = edited_boxes

    def _images(self, image):
        import numpy as np

        return self.normal_boxes if np.asarray(image)[0, 0, 0] > 100 else self.edited_boxes

    def union(self, image, prompt):
        import numpy as np

        box = self._images(image).get(prompt)
        mask = np.zeros((image.height, image.width), dtype=bool)
        if box is None:
            return mask
        x1, y1, x2, y2 = box
        mask[y1:y2, x1:x2] = True
        return mask

    def instances(self, image, prompt):
        mask = self.union(image, prompt)
        return [mask] if mask.any() else []


def _dispatch(dataset, scene, anomaly_type, normal_boxes, edited_boxes):
    """Run the real dispatch path for one type and return (strategy, rule, mask)."""
    from PIL import Image

    import numpy as np

    from clas.config import CLASConfig
    from clas.masking.builder import MaskBuilder
    from clas.masking.change_hint import profile_for
    from clas.masking.strategies import StrategyContext

    builder = MaskBuilder(CLASConfig(), segmenter=_TwoStateSegmenter(
        normal_boxes, edited_boxes))
    entry = builder.strategy_for(dataset, scene, anomaly_type)

    normal = Image.fromarray(np.full((64, 64, 3), 200, dtype=np.uint8))
    edited = Image.fromarray(np.full((64, 64, 3), 40, dtype=np.uint8))
    context = StrategyContext(
        normal=normal, generated=edited,
        prompts=entry.get("objects", []),
        segmenter=builder.segmenter, min_area=10,
        hint_config=profile_for(""), cache={},
    )
    mask, used = builder._dispatch(
        entry["strategy"].upper(), entry.get("rule"), scene, anomaly_type,
        context, entry.get("objects", []),
    )
    return entry["strategy"], used, mask


def test_dispatch_sds_labels_only_the_vanished_region():
    """A liquid-emptied anomaly must return exactly the liquid that disappeared.

    ``fewer_screws`` is *not* the right type to test here: a decrease in a bag is
    a scene-prior rule (bag minus parts, Eq. 4), because the bag interior has to
    be covered rather than only the set difference. The liquid types are the ones
    where a symmetric difference is the annotation.
    """
    boxes = {"liquid": (16, 16, 48, 48)}
    strategy, rule, mask = _dispatch(
        "LOCO", "juice_bottle", "liquid_missing",
        normal_boxes=boxes, edited_boxes={},   # the bottle is empty
    )
    assert strategy == "SDS"
    assert "symmetric" in rule
    assert mask.any(), "the vanished liquid must be labelled"
    assert mask[32, 32]


def test_dispatch_sds_labels_only_the_shortened_part():
    """A length anomaly labels the missing segment, not the whole object."""
    strategy, _rule, mask = _dispatch(
        "LOCO", "screw_bag", "screw_too_short",
        normal_boxes={"screw": (10, 20, 54, 44)},   # long screw in the source
        edited_boxes={"screw": (10, 20, 30, 44)},   # shortened in the edit
    )
    assert strategy == "SDS"
    assert mask[32, 40], "the missing tail must be labelled"
    assert not mask[32, 20], "the remaining body must stay unlabelled"


def test_dispatch_pus_covers_both_ends_of_a_move():
    boxes_before = {"cable": (8, 8, 20, 20)}
    boxes_after = {"cable": (40, 40, 52, 52)}
    strategy, rule, mask = _dispatch(
        "LOCO", "splicing_connectors", "asymmetric_cables",
        normal_boxes=boxes_before, edited_boxes=boxes_after,
    )
    assert strategy == "PUS"
    assert mask[14, 14], "the origin must be labelled"
    assert mask[46, 46], "and so must the destination"


def test_dispatch_cis_reports_instance_selection():
    boxes = (8, 8, 24, 24)
    strategy, rule, mask = _dispatch(
        "VID-AD", "Balls", "Placement",
        normal_boxes={"ball": boxes}, edited_boxes={"ball": (36, 36, 52, 52)},
    )
    assert strategy == "CIS"
    assert "instance" in rule


def test_srs_dispatch_reports_the_concrete_rule_name():
    """The mask record must say which prior ran, not just "SRS"."""
    from PIL import Image

    import numpy as np

    from clas.config import CLASConfig
    from clas.masking.builder import MaskBuilder
    from clas.masking.change_hint import profile_for
    from clas.masking.strategies import StrategyContext

    builder = MaskBuilder(CLASConfig(), segmenter=_TwoStateSegmenter({}, {}))
    image = Image.fromarray(np.full((32, 32, 3), 60, dtype=np.uint8))
    seen = set()
    for dataset in ("LOCO", "VID-AD"):
        for scene, anomaly_type, entry in _entries(dataset):
            if entry.get("strategy", "").upper() != "SRS":
                continue
            context = StrategyContext(
                normal=image, generated=image,
                prompts=entry.get("objects", []),
                segmenter=builder.segmenter, min_area=5,
                hint_config=profile_for(""), cache={},
            )
            _mask, used = builder._dispatch(
                "SRS", entry.get("rule"), scene, anomaly_type, context,
                entry.get("objects", []),
            )
            assert used != "scene_rule", (
                f"{dataset}/{scene}/{anomaly_type} reports the useless label "
                f"'scene_rule' instead of the rule that ran"
            )
            seen.add(used)
    # The pushpins and screw_bag rules must be distinguishable from each other.
    assert {"pushpins_increase", "pushpins_decrease", "pushpins_divider"} <= seen
    assert {"bag_decrease", "washer_increase"} <= seen


def test_dispatch_srs_reaches_the_cookies_rule():
    strategy, rule, mask = _dispatch(
        "VID-AD", "Cookies", "Relation",
        normal_boxes={"cookie": (6, 6, 22, 22)},
        edited_boxes={"cookie": (6, 6, 22, 22)},
    )
    assert (strategy, rule) == ("SRS", "cookies_relation")
    assert mask.any()


def test_dispatch_never_silently_falls_back_for_a_mapped_type():
    """Every type in both libraries must reach its declared strategy."""
    from PIL import Image

    import numpy as np

    from clas.config import CLASConfig
    from clas.masking.builder import MaskBuilder
    from clas.masking.change_hint import profile_for
    from clas.masking.strategies import StrategyContext

    builder = MaskBuilder(CLASConfig(), segmenter=_TwoStateSegmenter({}, {}))
    normal = Image.fromarray(np.full((32, 32, 3), 200, dtype=np.uint8))
    edited = Image.fromarray(np.full((32, 32, 3), 40, dtype=np.uint8))

    for dataset in ("LOCO", "VID-AD"):
        for scene, anomaly_type, entry in _entries(dataset):
            context = StrategyContext(
                normal=normal, generated=edited,
                prompts=entry.get("objects", []),
                segmenter=builder.segmenter, min_area=5,
                hint_config=profile_for(""), cache={},
            )
            _mask, used = builder._dispatch(
                entry["strategy"].upper(), entry.get("rule"), scene,
                anomaly_type, context, entry.get("objects", []),
            )
            assert "fallback" not in used, (
                f"{dataset}/{scene}/{anomaly_type} fell back to {used}; "
                f"its strategy entry does not resolve"
            )
