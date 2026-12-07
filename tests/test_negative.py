"""Negative-constraint stripping and the ablation case loader."""

from __future__ import annotations

import json

import pytest

from clas.prompts.negative import (
    is_negative,
    review_markdown,
    split_clauses,
    split_sentences,
    strip_library,
    strip_negative,
)


# -- sentence and clause splitting ------------------------------------------
def test_split_sentences_uses_strong_separators_only():
    parts = split_sentences("Do X; keep Y unchanged, and Z too. Then stop.")
    # Semicolons and periods both end a sentence; commas do not.
    assert parts[0] == "Do X"
    assert "keep Y unchanged, and Z too" in parts
    assert parts[-1] == "Then stop"


def test_split_sentences_handles_chinese_punctuation():
    parts = split_sentences("只移除杏仁。不要新增燕麦；其余保持不变")
    assert len(parts) == 3


def test_split_sentences_of_empty_string_is_empty():
    assert split_sentences("") == []


def test_split_clauses_splits_on_commas_in_both_languages():
    assert split_clauses("a, b, c") == ["a", "b", "c"]
    assert split_clauses("甲，乙") == ["甲", "乙"]


# -- negativity detection ----------------------------------------------------
@pytest.mark.parametrize("clause", [
    "do not add oatmeal",
    "never touch the fruit",
    "keep the divider unchanged",
    "the labels must stay exactly as they are",
    "the background remains unchanged",
    "avoid changing the cables",
    "without adding extra parts",
])
def test_english_negative_clauses_are_detected(clause):
    assert is_negative(clause)


@pytest.mark.parametrize("clause", [
    "不要新增燕麦",
    "绝对不要动螺母",
    "上方的麦片保持不变",
    "其余零件原样保留",
])
def test_chinese_negative_clauses_are_detected(clause):
    assert is_negative(clause)


@pytest.mark.parametrize("clause", [
    "Remove all the almonds from the lower right compartment",
    "Add one yellow pushpin to the middle cell",
    "Make sure the change is clearly visible",
    "务必产生可见变化",
    "只移除右边格子里的杏仁",
])
def test_positive_clauses_are_not_detected(clause):
    assert not is_negative(clause)


def test_emphasis_is_not_treated_as_a_negative_constraint():
    clause = "make the change clearly visible"
    assert not is_negative(clause)
    assert is_negative("make sure the change is clearly visible, do not add anything")


# -- stripping ---------------------------------------------------------------
def test_strip_removes_the_trailing_negative_sentence():
    prompt = ("Remove only the almonds from the right compartment; "
              "do not add oatmeal; keep the fruit unchanged.")
    result = strip_negative(prompt)
    assert result.stripped == "Remove only the almonds from the right compartment"
    assert result.n_removed >= 1


def test_strip_keeps_the_positive_prefix_of_a_mixed_sentence():
    prompt = ("Add only oranges, with the amounts and positions of the other "
              "ingredients unchanged.")
    result = strip_negative(prompt)
    assert "Add only oranges" in result.stripped
    assert "unchanged" not in result.stripped.lower()


def test_strip_removes_chinese_negative_clauses():
    prompt = "只移除右边格子下方混合区里所有的杏仁,不要新增燕麦或任何食材,其余保持不变"
    result = strip_negative(prompt)
    assert "杏仁" in result.stripped
    assert "不要新增燕麦" not in result.stripped
    assert result.n_removed >= 1


def test_strip_never_returns_an_empty_prompt():
    prompt = "do not change anything; keep everything unchanged"
    result = strip_negative(prompt)
    assert result.stripped.strip()


def test_strip_of_a_fully_positive_prompt_is_a_no_op():
    prompt = "Remove one pushpin from the middle cell."
    result = strip_negative(prompt)
    assert result.stripped == "Remove one pushpin from the middle cell"
    assert result.removed == []


def test_strip_result_records_every_removed_clause():
    prompt = "Do X; do not do Y; never do Z."
    result = strip_negative(prompt)
    assert len(result.removed) >= 2
    assert result.to_dict()["original"] == prompt


def test_strip_handles_an_empty_prompt():
    result = strip_negative("")
    assert result.stripped == ""
    assert result.emptied


# -- library-level stripping -------------------------------------------------
def test_strip_library_removes_negatives_from_every_prompt(loco_library):
    stripped, rows = strip_library(loco_library)
    assert len(rows) == sum(len(scene) for scene in loco_library)
    assert all(row["stripped"].strip() for row in rows), "no prompt may become empty"
    assert sum(row["n_removed"] for row in rows) > 0
    # Structure is preserved
    assert set(stripped.scenes) == set(loco_library.scenes)
    for name, scene in loco_library.scenes.items():
        assert set(stripped.scenes[name].anomalies) == set(scene.anomalies)


def test_strip_library_preserves_the_anomaly_descriptions(loco_library):
    stripped, _ = strip_library(loco_library)
    for scene in loco_library:
        for spec in scene.anomalies.values():
            assert stripped.spec(scene.name, spec.type).anomaly_desc == spec.anomaly_desc


def test_strip_library_can_write_to_disk(loco_library, tmp_path):
    out = tmp_path / "stripped.json"
    strip_library(loco_library, output=out)
    assert out.exists()
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert "breakfast_box" in payload


def test_strip_library_reduces_the_negative_markers(vidad_library):
    stripped, rows = strip_library(vidad_library)
    assert sum(row["n_removed"] for row in rows) > 0
    for scene in stripped:
        for spec in scene.anomalies.values():
            assert all(prompt.strip() for prompt in spec.prompts)


# -- review markdown ---------------------------------------------------------
def test_review_markdown_is_a_valid_table():
    rows = [{"scene": "s", "anomaly_type": "t", "original": "a|b",
             "stripped": "a", "removed": ["b"], "n_removed": 1}]
    text = review_markdown(rows, title="check")
    assert text.startswith("# check")
    assert "| scene | type |" in text
    assert "a\\|b" in text, "pipes in prompts must be escaped"


def test_review_markdown_marks_empty_prompts():
    rows = [{"scene": "s", "anomaly_type": "t", "original": "x",
             "stripped": "", "removed": ["x"], "n_removed": 1}]
    assert "**(empty)**" in review_markdown(rows)


# -- ablation case loader ----------------------------------------------------
def test_load_cases_normalises_scene_and_category(tmp_path):
    from clas.cli.ablate import load_cases

    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps({
        "case_id": "c1", "dataset": "LOCO", "category": "breakfast_box",
        "anomaly_type": "almonds_missing", "source": "/x/1.png",
        "prompt": "Remove the almonds.",
    }) + "\n", encoding="utf-8")
    cases = load_cases(path)
    assert cases[0]["scene"] == "breakfast_box"
    assert cases[0]["category"] == "breakfast_box"


def test_load_cases_accepts_a_json_list(tmp_path):
    from clas.cli.ablate import load_cases

    path = tmp_path / "cases.json"
    path.write_text(json.dumps([{
        "case_id": "c1", "dataset": "LOCO", "scene": "pushpins",
        "anomaly_type": "fewer_pushpins", "source": "/x/1.png", "prompt": "p",
    }]), encoding="utf-8")
    assert len(load_cases(path)) == 1


def test_load_cases_rejects_a_case_without_an_id(tmp_path):
    from clas.cli.ablate import load_cases

    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps({"dataset": "LOCO"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_cases(path)


def test_arm_definitions_match_the_paper():
    from clas.cli.ablate import ARMS

    assert ARMS["full"]["use_judge"] and not ARMS["full"]["strip"]
    assert ARMS["noneg"]["use_judge"] and ARMS["noneg"]["strip"]
    assert not ARMS["noqc"]["use_judge"]
    assert ARMS["full"]["max_attempts"] == 3       # K = 2 extra attempts
    assert ARMS["noqc"]["max_attempts"] == 1
