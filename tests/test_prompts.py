"""Prompt library and constraint taxonomy."""

from __future__ import annotations

import random

import pytest

from clas.prompts.library import PromptLibrary, SceneSpec, render_slots
from clas.prompts.template import DEFAULT_GLOBAL_PRESERVATION, StructuredPrompt, compose
from clas.taxonomy import CONSTRAINT_CLASSES, MIXED_CLASS, ClassTaxonomy, TaxonomyEntry


# -- library loading ---------------------------------------------------------
def test_bundled_libraries_load(loco_library, vidad_library):
    assert len(loco_library) == 5
    assert len(vidad_library) == 10
    assert loco_library.dataset == "LOCO"
    assert vidad_library.dataset == "VID-AD"


def test_every_scene_has_a_normal_description(loco_library, vidad_library):
    for library in (loco_library, vidad_library):
        for scene in library:
            assert scene.normal_desc.strip(), f"{scene.name} lacks normal_desc"
            assert len(scene) > 0, f"{scene.name} has no anomaly types"


def test_every_anomaly_type_has_a_prompt_and_description(loco_library, vidad_library):
    for library in (loco_library, vidad_library):
        for scene in library:
            for spec in scene.anomalies.values():
                assert spec.prompts, f"{scene.name}/{spec.type} has no prompt"
                assert spec.anomaly_desc.strip(), f"{scene.name}/{spec.type} lacks anomaly_desc"
                for prompt in spec.prompts:
                    assert prompt.strip()


def test_english_and_chinese_libraries_agree_on_shape(loco_library, loco_library_zh):
    assert set(loco_library.scenes) == set(loco_library_zh.scenes)
    for scene_name, scene in loco_library.scenes.items():
        other = loco_library_zh.scenes[scene_name]
        assert len(scene) == len(other)
        for spec in scene.anomalies.values():
            counterpart = other.anomalies[spec.type_zh]
            assert len(spec.prompts) == len(counterpart.prompts)
            assert spec.constraint == counterpart.constraint


def test_prompt_library_round_trips_through_dict(loco_library):
    payload = loco_library.to_dict()
    rebuilt = PromptLibrary.from_dict(payload, dataset="LOCO")
    assert set(rebuilt.scenes) == set(loco_library.scenes)
    for scene_name, scene in loco_library.scenes.items():
        assert len(rebuilt.scenes[scene_name]) == len(scene)


def test_unknown_scene_and_type_raise(loco_library):
    with pytest.raises(KeyError):
        loco_library.scene("does_not_exist")
    with pytest.raises(KeyError):
        loco_library.spec("breakfast_box", "does_not_exist")


# -- slot rendering ----------------------------------------------------------
def test_render_slots_replaces_known_placeholders():
    rng = random.Random(0)
    text = render_slots("add {count} {color} ones", "en", rng)
    assert "{count}" not in text and "{color}" not in text
    assert any(word in text for word in ("one", "two", "three"))
    assert any(word in text for word in ("red", "blue", "yellow", "green",
                                         "black", "white", "orange"))


def test_render_slots_leaves_unknown_placeholders_alone():
    assert render_slots("keep {unknown} as is", "en") == "keep {unknown} as is"


def test_render_slots_supports_chinese():
    rng = random.Random(1)
    text = render_slots("把液体改成{color}色", "zh", rng)
    assert "{color}" not in text


def test_sample_types_covers_the_scene_cyclically(loco_library):
    rng = random.Random(3)
    types = loco_library.sample_types("pushpins", 10, rng)
    assert len(types) == 10
    assert set(types) == set(loco_library.types("pushpins"))


def test_sample_types_empty_scene_returns_empty():
    library = PromptLibrary({"empty": SceneSpec(name="empty")})
    assert library.sample_types("empty", 3) == []


# -- seven-part prompt -------------------------------------------------------
def test_structured_prompt_renders_all_five_parts():
    prompt = StructuredPrompt(
        instruction="Remove",
        target="the almonds in the lower right compartment",
        change="all almonds",
        negative=["do not add oatmeal", "keep the fruit unchanged"],
    ).render()
    assert "Edit instruction: Remove" in prompt
    assert "Target localization:" in prompt
    assert "Negative constraints: do not add oatmeal; keep the fruit unchanged" in prompt
    assert "Global preservation:" in prompt


def test_structured_prompt_omits_empty_parts():
    prompt = StructuredPrompt(instruction="Remove", change="all almonds").render()
    assert "Target localization" not in prompt
    assert "Negative constraints" not in prompt


def test_without_negative_drops_only_part_four():
    original = StructuredPrompt(
        instruction="Remove", change="all almonds", negative=["do not add oatmeal"]
    )
    stripped = original.without_negative()
    assert stripped.negative == []
    assert "do not add oatmeal" not in stripped.render()
    assert "Remove" in stripped.render()


def test_compact_render_has_no_headers():
    prompt = StructuredPrompt(
        instruction="Remove", change="all almonds", with_headers=False
    ).render()
    assert "Edit instruction" not in prompt
    assert prompt.endswith(".")


def test_compose_joins_parts_in_order():
    text = compose("Add", "one pushpin", target="the middle cell",
                   negative=["keep the divider intact"])
    assert text.index("Add") < text.index("middle cell") < text.index("keep the divider")


def test_global_preservation_default_is_used():
    prompt = StructuredPrompt(instruction="Remove", change="x").render()
    assert DEFAULT_GLOBAL_PRESERVATION.split(":")[0] in prompt


# -- taxonomy ----------------------------------------------------------------
def test_taxonomy_has_seven_classes():
    assert len(CONSTRAINT_CLASSES) == 7
    assert CONSTRAINT_CLASSES[0] == "Quantity"
    assert MIXED_CLASS == "Mixed"


def test_taxonomy_lookup_by_english_and_chinese(taxonomy):
    assert taxonomy.of("LOCO", "breakfast_box", "almonds_missing") == "Quantity"
    assert taxonomy.of("LOCO", "breakfast_box", "杏仁缺失") == "Quantity"
    assert taxonomy.of("LOCO", "breakfast_box", "fruit_replaced") == "Category"


def test_taxonomy_maps_mix_to_mixed(taxonomy):
    assert taxonomy.of("VID-AD", "Balls", "Mix") == "Mixed"


def test_every_library_type_is_mapped(taxonomy, loco_library, vidad_library):
    missing = []
    for library in (loco_library, vidad_library):
        for scene in library:
            for spec in scene.anomalies.values():
                if taxonomy.lookup(library.dataset, scene.name, spec.type) is None:
                    missing.append(f"{library.dataset}/{scene.name}/{spec.type}")
    assert not missing, f"unmapped anomaly types: {missing}"


def test_taxonomy_lookup_default_and_none(taxonomy):
    assert taxonomy.lookup("LOCO", "nowhere", "nothing") is None
    assert taxonomy.lookup("LOCO", "nowhere", "nothing", default="Quantity") == "Quantity"


def test_taxonomy_rejects_unknown_class():
    taxonomy = ClassTaxonomy()
    with pytest.raises(ValueError):
        taxonomy.register(TaxonomyEntry("D", "s", "t", "NotAClass"))


def test_taxonomy_wildcard_fallback():
    taxonomy = ClassTaxonomy()
    taxonomy.register(TaxonomyEntry("D", "s", "*", "Color"))
    assert taxonomy.of("D", "s", "anything") == "Color"


def test_taxonomy_counts_sum_to_registry_size(taxonomy):
    assert sum(taxonomy.counts().values()) == len(taxonomy)
