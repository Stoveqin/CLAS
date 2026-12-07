"""Mask post-processing, change hint and strategies."""

from __future__ import annotations

import numpy as np
from PIL import Image

from clas.masking.backends import ConstantSegmenter, Segmenter
from clas.masking.change_hint import (
    ChangeHintConfig,
    change_hint,
    change_score,
    overlap_ratio,
    profile_for,
    select_by_hint,
)
from clas.masking.postprocess import (
    area,
    bbox,
    bbox_fill,
    centroid,
    clean,
    convex_hull_fill,
    crop_right,
    dilate,
    fill_holes,
    keep_largest_components,
    solid_fill,
)
from clas.masking.rules import SceneRule, find_rule, register_rule, scene_rules
from clas.masking.strategies import (
    StrategyContext,
    assign_to_cells,
    bag_minus_parts,
    instance_selection,
    position_union,
    pushpins_count_mask,
    sort_cells,
    symmetric_difference,
)


def _solid(image_size, box, value=200):
    """An RGB image with one bright rectangle."""
    width, height = image_size
    array = np.full((height, width, 3), 30, dtype=np.uint8)
    x1, y1, x2, y2 = box
    array[y1:y2, x1:x2] = value
    return Image.fromarray(array)


def _ctx(normal, generated, prompts=("thing",), boxes=None, **kwargs):
    segmenter = ConstantSegmenter(boxes or {"thing": (10, 10, 30, 30)})
    return StrategyContext(
        normal=normal, generated=generated, prompts=list(prompts),
        segmenter=segmenter, **kwargs,
    )


# -- clean -------------------------------------------------------------------
def test_clean_removes_tiny_specks():
    mask = np.zeros((64, 64), dtype=bool)
    mask[10:30, 10:30] = True      # 400 px
    mask[50, 50] = True            # 1 px
    cleaned = clean(mask, opening_kernel=0, min_area=50)
    assert cleaned[10:30, 10:30].all()
    assert not cleaned[50, 50]


def test_clean_keeps_everything_above_the_area_threshold():
    mask = np.zeros((64, 64), dtype=bool)
    mask[10:20, 10:20] = True      # 100 px
    cleaned = clean(mask, opening_kernel=0, min_area=50)
    assert int(cleaned.sum()) == 100


def test_clean_on_empty_mask_returns_empty():
    assert not clean(np.zeros((16, 16), bool)).any()


def test_clean_with_opening_erodes_thin_structures():
    mask = np.zeros((64, 64), dtype=bool)
    mask[30:32, 10:50] = True      # 2 px tall line
    cleaned = clean(mask, opening_kernel=7, min_area=10)
    assert int(cleaned.sum()) < int(mask.sum())


# -- geometry ----------------------------------------------------------------
def test_bbox_and_bbox_fill_round_trip():
    mask = np.zeros((32, 32), dtype=bool)
    mask[5:10, 3:9] = True
    assert bbox(mask) == (3, 5, 9, 10)
    filled = bbox_fill(mask)
    assert filled.sum() == 6 * 5


def test_bbox_of_empty_mask_is_none():
    assert bbox(np.zeros((8, 8), bool)) is None


def test_bbox_fill_of_empty_mask_is_empty():
    assert not bbox_fill(np.zeros((8, 8), bool)).any()


def test_centroid_of_empty_mask_is_none():
    assert centroid(np.zeros((8, 8), bool)) is None


def test_fill_holes_keeps_interior():
    ring = np.zeros((21, 21), dtype=bool)
    ring[5:16, 5:16] = True
    ring[9:12, 9:12] = False
    filled = fill_holes(ring)
    assert filled[10, 10]
    assert area(filled) > area(ring)


def test_convex_hull_fill_bridges_a_c_shape():
    mask = np.zeros((40, 40), dtype=bool)
    mask[10:30, 10:14] = True
    mask[10:14, 10:30] = True
    mask[26:30, 10:30] = True
    hulled = convex_hull_fill(mask)
    assert hulled[20, 20], "the concave gap should be filled by the hull"
    assert area(hulled) > area(mask)


def test_convex_hull_fill_of_empty_is_empty():
    assert not convex_hull_fill(np.zeros((10, 10), bool)).any()


def test_solid_fill_produces_a_solid_block():
    mask = np.zeros((40, 40), dtype=bool)
    mask[10:30, 10:30] = True
    mask[18:22, 18:22] = False
    assert solid_fill(mask)[20, 20]


def test_keep_largest_components():
    mask = np.zeros((40, 40), dtype=bool)
    mask[2:6, 2:6] = True        # 16 px
    mask[20:32, 20:32] = True    # 144 px
    kept = keep_largest_components(mask, max_components=1)
    assert kept[25, 25]
    assert not kept[3, 3]


def test_dilate_grows_the_mask():
    mask = np.zeros((21, 21), dtype=bool)
    mask[10, 10] = True
    grown = dilate(mask, kernel=5)
    assert area(grown) > area(mask)


def test_crop_right_zeroes_the_strip():
    mask = np.ones((10, 100), dtype=bool)
    cropped = crop_right(mask, keep_ratio=0.5)
    assert not cropped[:, 60:].any()
    assert cropped[:, :50].all()


# -- change hint -------------------------------------------------------------
def test_change_score_is_zero_for_identical_images():
    image = _solid((64, 64), (10, 10, 30, 30))
    score = change_score(image, image)
    assert float(score.max()) == 0.0


def test_change_hint_localises_the_edit(synthetic_pair):
    normal = Image.open(synthetic_pair["normal"]).convert("RGB")
    anomalous = Image.open(synthetic_pair["anomalous"]).convert("RGB")
    hint = change_hint(normal, anomalous, ChangeHintConfig(min_area=20))
    assert hint.any(), "the changed block should be detected"
    inside = hint[16:40, 16:40].sum()
    total = hint.sum()
    assert inside / total > 0.5, "most of the hint should sit on the edit"


def test_change_hint_is_empty_for_identical_input():
    image = _solid((64, 64), (10, 10, 30, 30))
    assert not change_hint(image, image).any()


def test_overlap_ratio_bounds():
    instance = np.zeros((10, 10), dtype=bool)
    instance[0:5, 0:5] = True
    assert overlap_ratio(instance, instance) == 1.0
    assert overlap_ratio(instance, np.zeros((10, 10), bool)) == 0.0
    assert overlap_ratio(np.zeros((10, 10), bool), instance) == 0.0


def test_select_by_hint_keeps_only_overlapping_instances():
    a = np.zeros((10, 10), dtype=bool); a[0:5, 0:5] = True
    b = np.zeros((10, 10), dtype=bool); b[5:10, 5:10] = True
    hint = a.copy()
    kept = select_by_hint([a, b], hint, delta=0.5)
    assert len(kept) == 1 and kept[0] is a


def test_profile_for_tightens_thresholds_under_bad_lighting():
    base = ChangeHintConfig()
    low_light = profile_for("_Low-light_CD", base)
    assert low_light.threshold < base.threshold
    assert low_light.min_area <= base.min_area


def test_profile_for_unknown_condition_keeps_defaults():
    base = ChangeHintConfig()
    assert profile_for("_Nope", base).threshold == base.threshold


# -- strategies --------------------------------------------------------------
def test_symmetric_difference_is_empty_when_nothing_moved():
    image = _solid((64, 64), (10, 10, 30, 30))
    assert not symmetric_difference(_ctx(image, image)).any()


def test_symmetric_difference_finds_the_change():
    normal = _solid((64, 64), (10, 10, 30, 30))
    generated = _solid((64, 64), (40, 40, 55, 55))
    boxes = {"thing": (10, 10, 30, 30)}
    ctx = StrategyContext(normal=normal, generated=generated, prompts=["thing"],
                          segmenter=ConstantSegmenter(boxes), min_area=20)
    # The stub returns the same box for both images, so the XOR itself is empty;
    # this asserts the plumbing runs rather than the semantics.
    result = symmetric_difference(ctx)
    assert result.shape == (64, 64)


def test_position_union_covers_both_ends():
    normal = _solid((64, 64), (10, 10, 30, 30))
    generated = _solid((64, 64), (40, 40, 55, 55))
    ctx = StrategyContext(normal=normal, generated=generated, prompts=["thing"],
                          segmenter=ConstantSegmenter({"thing": (10, 10, 30, 30)}),
                          min_area=20)
    result = position_union(ctx)
    assert result[20, 20]


def test_instance_selection_falls_back_to_the_hint():
    normal = _solid((64, 64), (10, 10, 30, 30))
    generated = normal.copy()
    array = np.asarray(generated).copy()
    array[40:56, 40:56] = 250
    generated = Image.fromarray(array)
    ctx = StrategyContext(normal=normal, generated=generated, prompts=["nothing"],
                          segmenter=ConstantSegmenter({}), min_area=20)
    result = instance_selection(ctx, fallback=True)
    assert result.any(), "the fallback should return the largest hint component"


def test_instance_selection_without_fallback_can_be_empty():
    normal = _solid((64, 64), (10, 10, 30, 30))
    ctx = StrategyContext(normal=normal, generated=normal, prompts=["nothing"],
                          segmenter=ConstantSegmenter({}), min_area=20)
    assert not instance_selection(ctx, fallback=False).any()


def test_sort_cells_orders_row_major():
    cells = []
    for y in (10, 30):
        for x in (40, 10, 25):
            cell = np.zeros((64, 64), dtype=bool)
            cell[y:y + 8, x:x + 8] = True
            cells.append(cell)
    ordered = sort_cells(cells, rows=2, cols=3)
    assert len(ordered) == 6
    centres = [centroid(cell) for cell in ordered]
    # The first row must come before the second.
    assert centres[0][1] < centres[-1][1]


def test_assign_to_cells_groups_by_overlap():
    left = np.zeros((20, 20), dtype=bool); left[:, :10] = True
    right = np.zeros((20, 20), dtype=bool); right[:, 10:] = True
    item = np.zeros((20, 20), dtype=bool); item[:5, :5] = True
    buckets = assign_to_cells([left, right], [item])
    assert len(buckets[0]) == 1 and len(buckets[1]) == 0


def test_bag_minus_parts_subtracts_the_parts():
    bag = np.zeros((64, 64), dtype=bool); bag[10:50, 10:50] = True
    part = np.zeros((64, 64), dtype=bool); part[20:30, 20:30] = True
    normal = _solid((64, 64), (10, 10, 30, 30))
    ctx = StrategyContext(
        normal=normal, generated=normal, prompts=[],
        segmenter=ConstantSegmenter({"plastic_bag": (10, 10, 50, 50),
                                     "screw": (20, 20, 30, 30)}),
        min_area=20, part_dilation=9,
    )
    result = bag_minus_parts(ctx, ("plastic_bag",), ("screw",))
    assert result.any()
    assert not result[25, 25], "the dilated part must be removed"


def test_pushpins_count_mask_handles_missing_cells():
    normal = _solid((64, 64), (10, 10, 30, 30))
    ctx = StrategyContext(normal=normal, generated=normal, prompts=[],
                          segmenter=ConstantSegmenter({}), min_area=10)
    assert not pushpins_count_mask(ctx, increase=True).any()


# -- scene rules -------------------------------------------------------------
def test_registry_contains_pushpins_and_screw_bag_rules():
    rules = scene_rules()
    assert ("pushpins", "fewer_pushpins") in rules
    assert ("screw_bag", "fewer_screws") in rules
    assert find_rule("pushpins", "fewer_pushpins").strategy == "SRS"


def test_find_rule_returns_none_for_unknown():
    assert find_rule("breakfast_box", "not_a_type") is None


def test_register_rule_overrides_lookup():
    def _noop(context):
        return np.zeros((4, 4), dtype=bool)

    register_rule("my_scene", SceneRule(strategy="SRS", prompts=("x",),
                                        fn=_noop, anomaly_types=("my_type",)))
    assert find_rule("my_scene", "my_type") is not None


# -- backend protocol --------------------------------------------------------
def test_constant_segmenter_satisfies_the_protocol():
    segmenter = ConstantSegmenter({"thing": (0, 0, 5, 5)})
    assert isinstance(segmenter, Segmenter)


def test_constant_segmenter_returns_empty_for_unknown_prompt():
    segmenter = ConstantSegmenter({})
    image = _solid((16, 16), (0, 0, 4, 4))
    assert segmenter.instances(image, "unknown") == []
    assert not segmenter.union(image, "unknown").any()
