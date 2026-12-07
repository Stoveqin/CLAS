"""CLI wiring: every sub-command parses, and the offline ones produce output."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from clas.cli.main import build_parser, main


def test_parser_builds_and_requires_a_subcommand():
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])


@pytest.mark.parametrize("argv", [
    ["gen", "--dry-run"],
    ["mask"],
    ["eval", "--records", "x.jsonl"],
    ["quality", "--synthetic", "a", "--real", "b"],
    ["prompts"],
    ["ablate", "--cases", "c.jsonl", "--arm", "full"],
    ["report", "--records", "x.jsonl"],
])
def test_every_subcommand_parses(argv):
    args = build_parser().parse_args(argv)
    assert args.command == argv[0]
    assert callable(args.func)


def test_version_exits_zero(capsys):
    with pytest.raises(SystemExit) as excinfo:
        build_parser().parse_args(["--version"])
    assert excinfo.value.code == 0
    assert "clas" in capsys.readouterr().out


# -- prompts ----------------------------------------------------------------
def test_prompts_command_lists_types(capsys):
    assert main(["prompts", "--scene", "pushpins"]) == 0
    out = capsys.readouterr().out
    assert "more_pushpins_one_cell" in out
    assert "Quantity" in out


def test_prompts_command_json_output(capsys):
    assert main(["prompts", "--library", "vid_ad", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert "Balls" in payload


# -- gen --dry-run -----------------------------------------------------------
def test_gen_dry_run_prints_prompts_without_calling_the_api(tmp_dataset, capsys):
    root = tmp_dataset(scenes=("breakfast_box",))
    code = main(["gen", "--dry-run", "--normal-root", str(root),
                 "--scenes", "breakfast_box", "--types", "almonds_missing"])
    assert code == 0
    out = capsys.readouterr().out
    assert "almonds_missing" in out
    assert "Quantity" in out


def test_gen_dry_run_with_normal_mode(tmp_dataset, capsys):
    root = tmp_dataset(scenes=("breakfast_box",))
    code = main(["gen", "--dry-run", "--normal-root", str(root),
                 "--scenes", "breakfast_box", "--mode", "both",
                 "--types", "almonds_missing"])
    assert code == 0
    assert "NORMAL sample" in capsys.readouterr().out


def test_gen_reports_a_missing_dataset_root(tmp_path):
    """A real run needs the dataset; only a dry run may proceed without it."""
    assert main(["gen", "--normal-root", str(tmp_path / "nope")]) == 2


def test_gen_reports_a_dataset_without_matching_scenes(tmp_dataset):
    root = tmp_dataset(scenes=("not_in_the_library",))
    assert main(["gen", "--dry-run", "--normal-root", str(root)]) == 2


# -- report ------------------------------------------------------------------
def test_report_builds_markdown_from_records(records_file, tmp_path):
    out = tmp_path / "report.md"
    assert main(["report", "--records", str(records_file), "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert "Screening pass rate" in text
    assert "breakfast_box" in text
    assert out.with_suffix(".json").exists()


def test_report_handles_no_records(tmp_path):
    assert main(["report", "--records", str(tmp_path / "missing.jsonl"),
                 "--out", str(tmp_path / "r.md")]) == 1


# -- eval --------------------------------------------------------------------
def _write_pair(tmp_path):
    rng = np.random.default_rng(0)
    normal = rng.integers(40, 200, (64, 64, 3), dtype=np.uint8)
    anomalous = normal.copy()
    anomalous[16:40, 16:40] = 5
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[16:40, 16:40] = 255

    (tmp_path / "normal").mkdir()
    (tmp_path / "anom").mkdir()
    (tmp_path / "masks").mkdir()
    (tmp_path / "refs").mkdir()
    Image.fromarray(normal).save(tmp_path / "normal" / "000.png")
    Image.fromarray(anomalous).save(tmp_path / "anom" / "000_v0.png")
    Image.fromarray(mask).save(tmp_path / "masks" / "000_v0_mask.png")
    Image.fromarray(mask).save(tmp_path / "refs" / "000_v0_mask.png")

    records = [{
        "dataset": "LOCO", "scene": "breakfast_box", "category": "breakfast_box",
        "anomaly_type": "almonds_missing", "constraint": "Quantity",
        "source": str(tmp_path / "normal" / "000.png"),
        "image": str(tmp_path / "anom" / "000_v0.png"),
        "mask": str(tmp_path / "masks" / "000_v0_mask.png"),
        "passed": True, "attempts": 1,
        "judge": {"pass": True, "target_anomaly_present": True,
                  "change_visible": True, "non_target_parts_preserved": True,
                  "wrong_object_changed": False, "extra_unrelated_change": False},
    }]
    path = tmp_path / "records.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in records) + "\n",
                    encoding="utf-8")
    return path, tmp_path


def test_eval_computes_agreement_and_fidelity(tmp_path):
    records, root = _write_pair(tmp_path)
    out = tmp_path / "eval.json"
    code = main(["eval", "--records", str(records),
                 "--reference-root", str(root / "refs"), "--out", str(out)])
    assert code == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["n_records"] == 1
    assert payload["mask_agreement"]["iou_mean"] == 1.0
    assert payload["fidelity"]["change_in_target"] > 0.0
    assert payload["screening"]["by_group"]["breakfast_box"]["pass_rate"] == 1.0


def test_eval_without_records_arg_fails():
    assert main(["eval"]) == 2


def test_eval_without_reference_masks_still_reports_fidelity(tmp_path):
    records, _root = _write_pair(tmp_path)
    out = tmp_path / "eval.json"
    assert main(["eval", "--records", str(records), "--out", str(out)]) == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["mask_agreement"] is None
    assert payload["fidelity"] is not None


# -- mask (stub backend) -----------------------------------------------------
def test_mask_command_writes_masks_with_the_object_union_fallback(tmp_path):
    """Exercise the mask CLI end-to-end with the deterministic stub backend."""
    from clas.config import CLASConfig
    from clas.masking.backends import ConstantSegmenter
    from clas.masking.builder import MaskBuilder

    root = tmp_path / "loco"
    good = root / "breakfast_box" / "train" / "good"
    good.mkdir(parents=True)
    rng = np.random.default_rng(2)
    normal = rng.integers(30, 200, (64, 64, 3), dtype=np.uint8)
    edited = normal.copy()
    edited[10:30, 10:30] = 250
    Image.fromarray(normal).save(good / "000.png")
    Image.fromarray(edited).save(tmp_path / "000_v0.png")

    config = CLASConfig(normal_root=str(root), output_root=str(tmp_path / "out"),
                        mask_root=str(tmp_path / "masks"))
    config.masking.save_overlay = True

    builder = MaskBuilder(config, segmenter=ConstantSegmenter(
        {"nuts": (10, 10, 30, 30)}
    ))
    records = [{
        "dataset": "LOCO", "scene": "breakfast_box", "task_dir": "breakfast_box",
        "anomaly_type": "almonds_missing", "constraint": "Quantity",
        "source": str(good / "000.png"),
        "output": str(tmp_path / "000_v0.png"), "passed": True,
    }]
    meta = tmp_path / "metadata.jsonl"
    meta.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    produced = builder.build_from_metadata(meta)
    assert len(produced) == 1
    assert Path(produced[0].mask).exists()
    mask = np.asarray(Image.open(produced[0].mask).convert("L")) > 127
    assert mask.any(), "the object-union fallback should find the labelled object"
    assert produced[0].strategy == "OBJ"


def test_mask_builder_rejects_an_unmapped_type(tmp_path):
    from clas.config import CLASConfig
    from clas.masking.backends import ConstantSegmenter
    from clas.masking.builder import MaskBuilder

    builder = MaskBuilder(CLASConfig(), segmenter=ConstantSegmenter({}))
    with pytest.raises(KeyError):
        builder.strategy_for("LOCO", "breakfast_box", "not_a_real_type")


# -- ablate ------------------------------------------------------------------
def test_ablate_reports_no_cases_for_missing_input(tmp_path):
    cases = tmp_path / "empty.jsonl"
    cases.write_text("", encoding="utf-8")
    assert main(["ablate", "--cases", str(cases), "--arm", "full",
                 "--out-root", str(tmp_path / "abl")]) == 1


def test_ablate_skips_already_completed_cases(tmp_path):
    cases = tmp_path / "cases.jsonl"
    cases.write_text(json.dumps({
        "case_id": "c1", "dataset": "LOCO", "scene": "breakfast_box",
        "anomaly_type": "almonds_missing", "source": "/nonexistent.png",
        "prompt": "Remove the almonds.",
    }) + "\n", encoding="utf-8")
    records = tmp_path / "abl" / "records" / "full.jsonl"
    records.parent.mkdir(parents=True)
    records.write_text(json.dumps({"case_id": "c1", "saved": True}) + "\n",
                       encoding="utf-8")
    # Everything is done, so no API key is needed and the command succeeds.
    assert main(["ablate", "--cases", str(cases), "--arm", "full",
                 "--out-root", str(tmp_path / "abl")]) == 0


# -- dry run without a dataset ----------------------------------------------
def test_dry_run_works_before_the_dataset_is_downloaded(tmp_path, capsys):
    """A dry run only prints prompts, so it must not require train/good."""
    code = main(["gen", "--dry-run", "--scenes", "breakfast_box",
                 "--types", "almonds_missing",
                 "--normal-root", str(tmp_path / "not-downloaded")])
    assert code == 0
    out = capsys.readouterr().out
    assert "almonds_missing" in out
    assert "Quantity" in out
    assert "Remove only all the almonds" in out


def test_dry_run_without_scenes_covers_the_whole_library(tmp_path, capsys):
    code = main(["gen", "--dry-run",
                 "--normal-root", str(tmp_path / "absent")])
    assert code == 0
    out = capsys.readouterr().out
    for scene in ("breakfast_box", "juice_bottle", "pushpins",
                  "screw_bag", "splicing_connectors"):
        assert scene in out


def test_dry_run_rejects_an_unknown_scene(tmp_path, capsys):
    code = main(["gen", "--dry-run", "--scenes", "not_a_scene",
                 "--normal-root", str(tmp_path / "absent")])
    assert code == 2
    assert "not_a_scene" in capsys.readouterr().err


def test_dry_run_labels_every_constraint(tmp_path, capsys):
    main(["gen", "--dry-run", "--scenes", "pushpins",
          "--normal-root", str(tmp_path / "absent")])
    out = capsys.readouterr().out
    assert "constraint=Quantity" in out
