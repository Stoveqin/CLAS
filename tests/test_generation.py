"""Generation: dataset discovery, prompt building, retry policy and records."""

from __future__ import annotations

import json
import random

import numpy as np
import pytest
from PIL import Image

from clas.config import CLASConfig
from clas.generation.dataset import base_scene, discover_task_dirs, split_condition
from clas.generation.prompts import (
    CONDITION_NOTES,
    LOCO_VARIATIONS,
    MODE_TEXT,
    build_normal_prompt,
    variation_hints,
)
from clas.quality.judge import JudgeVerdict, QualityJudge
from clas.quality.retry import run_with_retry


# -- dataset discovery -------------------------------------------------------
def test_split_condition_recognises_every_suffix():
    assert split_condition("Balls_Low-light_CD") == ("Balls", "_Low-light_CD")
    assert split_condition("Balls_Cable_BG") == ("Balls", "_Cable_BG")
    assert split_condition("Balls_Mesh_BG") == ("Balls", "_Mesh_BG")
    assert split_condition("Balls_Blurry_CD") == ("Balls", "_Blurry_CD")


def test_split_condition_passes_plain_names_through():
    assert split_condition("Balls") == ("Balls", "")


def test_base_scene_strips_only_the_condition():
    assert base_scene("Stationery_Blurry_CD") == "Stationery"
    assert base_scene("breakfast_box") == "breakfast_box"


def test_discover_task_dirs_finds_dataset_layout(tmp_dataset):
    root = tmp_dataset()
    tasks = discover_task_dirs(root)
    assert {task.name for task in tasks} == {"breakfast_box", "Balls"}
    assert all(task.scene in {"breakfast_box", "Balls"} for task in tasks)


def test_discover_task_dirs_respects_scene_filter(tmp_dataset):
    root = tmp_dataset()
    tasks = discover_task_dirs(root, scenes=["Balls"])
    assert [task.name for task in tasks] == ["Balls"]


def test_discover_task_dirs_respects_condition_filter(tmp_dataset):
    root = tmp_dataset(scenes=("Balls", "Balls_Low-light_CD"))
    assert [t.name for t in discover_task_dirs(root, conditions="")] == ["Balls"]
    assert [t.name for t in discover_task_dirs(root, conditions="_Low-light_CD")] == [
        "Balls_Low-light_CD"
    ]


def test_discover_task_dirs_rejects_a_missing_root(tmp_path):
    with pytest.raises(FileNotFoundError):
        discover_task_dirs(tmp_path / "nope")


def test_task_dir_lists_images(tmp_dataset):
    task = discover_task_dirs(tmp_dataset())[0]
    assert len(task.images()) == 2
    assert task.good_dir.name == "good"


# -- prompt building ---------------------------------------------------------
def test_normal_prompt_contains_the_normal_description():
    prompt = build_normal_prompt(scene="pushpins", normal_desc="one pin per cell")
    assert "one pin per cell" in prompt
    assert "NORMAL sample" in prompt


def test_normal_prompt_varies_by_mode():
    short = build_normal_prompt(scene="pushpins", normal_desc="d",
                               variation_mode="conservative")
    wide = build_normal_prompt(scene="pushpins", normal_desc="d",
                              variation_mode="diverse")
    assert MODE_TEXT["conservative"] in short
    assert MODE_TEXT["diverse"] in wide


def test_normal_prompt_includes_the_capture_condition_note():
    prompt = build_normal_prompt(scene="Balls", normal_desc="d", dataset="VID-AD",
                                 condition="_Low-light_CD")
    assert CONDITION_NOTES["_Low-light_CD"] in prompt


def test_normal_prompt_without_a_condition_has_no_note():
    prompt = build_normal_prompt(scene="Balls", normal_desc="d", dataset="VID-AD")
    assert "Capture condition" not in prompt


def test_normal_prompt_uses_scene_specific_hints():
    rng = random.Random(0)
    prompts = {build_normal_prompt(scene="breakfast_box", normal_desc="d", rng=rng)
               for _ in range(12)}
    assert any(hint in prompt for prompt in prompts
               for hint in LOCO_VARIATIONS["breakfast_box"])


def test_unknown_scene_gets_the_generic_hint():
    prompt = build_normal_prompt(scene="mystery", normal_desc="d")
    assert "slight, natural change" in prompt


def test_variation_hints_switches_dataset():
    assert variation_hints("VID-AD") is not LOCO_VARIATIONS
    assert "Sticks" in variation_hints("VID-AD")


def test_normal_prompt_forbids_masks_and_composites():
    prompt = build_normal_prompt(scene="pushpins", normal_desc="d")
    assert "black-and-white mask" in prompt
    assert "side-by-side composite" in prompt


# -- retry policy ------------------------------------------------------------
def _image(value: int = 128) -> Image.Image:
    return Image.fromarray(np.full((16, 16, 3), value, dtype=np.uint8))


def _verdict(passed: bool) -> JudgeVerdict:
    return JudgeVerdict(passed=passed, criteria={"change_visible": passed})


def test_retry_accepts_on_the_first_pass():
    calls = {"n": 0}

    def generate():
        calls["n"] += 1
        return _image()

    outcome = run_with_retry(generate, lambda image: _verdict(True), max_attempts=3)
    assert outcome.passed and outcome.attempts == 1
    assert calls["n"] == 1


def test_retry_regenerates_until_it_passes():
    calls = {"n": 0}
    verdicts = iter([False, False, True])

    def generate():
        calls["n"] += 1
        return _image()

    outcome = run_with_retry(generate, lambda image: _verdict(next(verdicts)),
                             max_attempts=3)
    assert outcome.passed and outcome.attempts == 3
    assert calls["n"] == 3
    assert len(outcome.history) == 3


def test_retry_stops_after_the_budget():
    calls = {"n": 0}

    def generate():
        calls["n"] += 1
        return _image()

    outcome = run_with_retry(generate, lambda image: _verdict(False), max_attempts=3)
    assert not outcome.passed
    assert calls["n"] == 3
    assert outcome.image is not None, "failures are kept by default"


def test_retry_without_judge_makes_one_attempt():
    calls = {"n": 0}

    def generate():
        calls["n"] += 1
        return _image()

    outcome = run_with_retry(generate, None, max_attempts=3)
    assert outcome.passed and calls["n"] == 1
    assert outcome.verdict is None


def test_retry_can_discard_failures():
    outcome = run_with_retry(lambda: _image(), lambda image: _verdict(False),
                             max_attempts=2, keep_failures=False)
    assert not outcome.passed and outcome.image is None


def test_retry_survives_a_generation_failure():
    results = iter([None, _image()])

    def generate():
        return next(results)

    outcome = run_with_retry(generate, lambda image: _verdict(True), max_attempts=3)
    assert outcome.passed and outcome.attempts == 2
    assert outcome.errors


def test_retry_accepts_an_image_when_the_judge_crashes():
    def boom(image):
        raise RuntimeError("judge offline")

    outcome = run_with_retry(lambda: _image(), boom, max_attempts=3)
    assert outcome.passed
    assert outcome.verdict is None
    assert any("judge error" in error for error in outcome.errors)


def test_retry_outcome_serialises():
    outcome = run_with_retry(lambda: _image(), lambda image: _verdict(True),
                             max_attempts=1)
    payload = outcome.to_dict()
    assert payload["passed"] is True
    assert payload["attempts"] == 1
    assert payload["verdict"]["pass"] is True


# -- judge parsing (no network) ----------------------------------------------
class _FakeClient:
    def __init__(self, payload):
        self.payload = payload

    def chat(self, model, messages, temperature=None, extra=None):
        from clas.utils.http import ChatResult

        return ChatResult(data={"choices": [{"message": {"content": self.payload}}]},
                          latency_s=0.5, usage={})


def _judge_with(payload: str) -> QualityJudge:
    from clas.config import JudgeConfig

    return QualityJudge(JudgeConfig(), client=_FakeClient(payload))


def test_judge_parses_a_passing_verdict():
    payload = json.dumps({
        "target_anomaly_present": True, "change_visible": True,
        "non_target_parts_preserved": True, "wrong_object_changed": False,
        "extra_unrelated_change": False, "confidence": 0.95, "reason": "ok",
    })
    judge = _judge_with(payload)
    verdict = judge.check_anomaly(_image(), _image(), scene="s",
                                  normal_desc="n", anomaly_desc="a")
    assert verdict.passed
    assert verdict.confidence == pytest.approx(0.95)
    assert verdict.failed_criteria() == []


def test_judge_fails_when_a_negative_criterion_is_true():
    payload = json.dumps({
        "target_anomaly_present": True, "change_visible": True,
        "non_target_parts_preserved": True, "wrong_object_changed": True,
        "extra_unrelated_change": False,
    })
    verdict = _judge_with(payload).check_anomaly(_image(), _image(), scene="s",
                                                 normal_desc="n", anomaly_desc="a")
    assert not verdict.passed
    assert "wrong_object_changed" in verdict.failed_criteria()


def test_judge_parses_fenced_json():
    payload = '```json\n{"normal_logic_correct": true, "anomaly_present": false,' \
              ' "quantity_correct": true, "type_correct": true,' \
              ' "placement_relation_correct": true,' \
              ' "extra_unrelated_change": false}\n```'
    verdict = _judge_with(payload).check_normal(_image(), _image(), scene="s",
                                                normal_desc="n")
    assert verdict.passed


def test_judge_treats_unparsable_output_as_a_failure():
    verdict = _judge_with("I cannot answer that.").check_anomaly(
        _image(), _image(), scene="s", normal_desc="n", anomaly_desc="a")
    assert not verdict.passed


def test_judge_normal_branch_fails_on_an_anomaly():
    payload = json.dumps({
        "normal_logic_correct": True, "anomaly_present": True,
        "quantity_correct": True, "type_correct": True,
        "placement_relation_correct": True, "extra_unrelated_change": False,
    })
    verdict = _judge_with(payload).check_normal(_image(), _image(), scene="s",
                                                normal_desc="n")
    assert not verdict.passed


def test_verdict_summary_lists_every_criterion():
    payload = json.dumps({
        "target_anomaly_present": True, "change_visible": False,
        "non_target_parts_preserved": True, "wrong_object_changed": False,
        "extra_unrelated_change": False,
    })
    verdict = _judge_with(payload).check_anomaly(_image(), _image(), scene="s",
                                                 normal_desc="n", anomaly_desc="a")
    summary = verdict.summary()
    assert "target anomaly presentY" in summary
    assert "change visibleN" in summary


# -- config ------------------------------------------------------------------
def test_config_paths_resolve_relative_to_the_file(tmp_path):
    from clas.config import load_config

    config_file = tmp_path / "cfg.yaml"
    config_file.write_text(
        "normal_root: data/LOCO\noutput_root: out/images\n"
        "generation:\n  max_regenerations: 1\n  samples_per_image: 2\n"
        "masking:\n  min_area: 77\n",
        encoding="utf-8",
    )
    config = load_config(config_file)
    assert config.normal_root == str((tmp_path / "data/LOCO").resolve())
    assert config.generation.max_regenerations == 1
    assert config.generation.samples_per_image == 2
    assert config.masking.min_area == 77


def test_config_defaults_are_sane():
    config = CLASConfig()
    assert config.generation.max_regenerations == 2
    assert config.generation.n_attempts(judge_enabled=True) == 3
    assert config.generation.n_attempts(judge_enabled=False) == 1
    assert config.masking.opening_kernel == 7
    assert config.masking.min_area == 50


def test_config_round_trips_through_yaml():
    from clas.config import dump_config, load_config
    import yaml

    config = CLASConfig()
    payload = yaml.safe_load(dump_config(config))
    assert payload["generation"]["max_side"] == config.generation.max_side
    assert payload["masking"]["hint_overlap"] == config.masking.hint_overlap
