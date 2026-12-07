"""Evaluation: overlap metrics, fidelity, screening statistics and paired tests."""

from __future__ import annotations

import numpy as np
import pytest

from clas.evaluation.fidelity import fidelity_score, ssim_map
from clas.evaluation.locality import LocalityConfig, locality
from clas.evaluation.masks import aggregate, aggregate_by, overlap
from clas.evaluation.quality import frechet_distance, kid_mmd
from clas.evaluation.screening import (
    criterion_rates,
    pass_rates,
    screening_table,
)
from clas.evaluation.stats import (
    compare_arms,
    paired_binary,
    paired_wilcoxon,
    summarise,
    win_rate,
)


# -- mask agreement ----------------------------------------------------------
def test_overlap_is_one_for_identical_masks():
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:6, 2:6] = True
    score = overlap(mask, mask)
    assert score.iou == 1.0 and score.dice == 1.0
    assert score.precision == 1.0 and score.recall == 1.0


def test_overlap_is_zero_for_disjoint_masks():
    a = np.zeros((10, 10), dtype=bool); a[0:2, 0:2] = True
    b = np.zeros((10, 10), dtype=bool); b[5:7, 5:7] = True
    score = overlap(a, b)
    assert score.iou == 0.0 and score.dice == 0.0


def test_overlap_scores_the_known_ratio():
    predicted = np.zeros((10, 10), dtype=bool); predicted[0:4, 0:4] = True   # 16
    reference = np.zeros((10, 10), dtype=bool); reference[0:2, 0:4] = True   # 8
    score = overlap(predicted, reference)
    assert score.intersection == 8
    assert score.iou == pytest.approx(8 / 16)
    assert score.precision == pytest.approx(8 / 16)
    assert score.recall == pytest.approx(1.0)


def test_overlap_of_two_empty_masks_is_perfect_agreement():
    empty = np.zeros((8, 8), dtype=bool)
    assert overlap(empty, empty).iou == 1.0


def test_overlap_of_empty_prediction_against_nonempty_reference():
    empty = np.zeros((8, 8), dtype=bool)
    reference = np.zeros((8, 8), dtype=bool); reference[0:2, 0:2] = True
    score = overlap(empty, reference)
    assert score.iou == 0.0 and score.recall == 0.0


def test_overlap_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        overlap(np.zeros((4, 4), bool), np.zeros((5, 5), bool))


def test_aggregate_reports_mean_and_median():
    a = np.zeros((10, 10), dtype=bool); a[0:2, 0:2] = True
    scores = [overlap(a, a), overlap(a, np.zeros((10, 10), bool))]
    result = aggregate(scores)
    assert result["n"] == 2
    assert result["iou_mean"] == pytest.approx(0.5)
    assert "iou_median" in result


def test_aggregate_of_nothing_returns_zero_count():
    assert aggregate([]) == {"n": 0}


def test_aggregate_by_groups():
    a = np.zeros((10, 10), dtype=bool); a[0:2, 0:2] = True
    scores = [overlap(a, a), overlap(a, a)]
    grouped = aggregate_by(scores, ["LOCO", "VID-AD"])
    assert set(grouped) == {"LOCO", "VID-AD"}
    assert grouped["LOCO"]["iou_mean"] == 1.0


# -- fidelity ----------------------------------------------------------------
def test_fidelity_of_an_identical_image_shows_no_change(synthetic_pair):
    score = fidelity_score(str(synthetic_pair["normal"]), str(synthetic_pair["normal"]),
                           str(synthetic_pair["mask"]))
    assert score is not None
    assert score["ssim_full"] == pytest.approx(1.0, abs=1e-4)
    assert score["leak_out_ratio"] == 0.0
    assert score["change_in_target"] == 0.0
    assert score["psnr_full"] > 60


def test_fidelity_detects_change_inside_the_target(synthetic_pair):
    score = fidelity_score(str(synthetic_pair["normal"]), str(synthetic_pair["anomalous"]),
                           str(synthetic_pair["mask"]))
    assert score is not None
    # The target mask is dilated by ``margin`` before scoring, so the changed
    # block occupies a smaller fraction of the (now larger) target region.
    assert score["change_in_target"] > 0.35, "the edit lies inside the target"
    assert score["leak_out_ratio"] < 0.05, "and barely leaks outside it"
    assert score["ssim_in_target"] < score["ssim_non_target"]


def test_fidelity_without_a_mask_uses_the_whole_image(synthetic_pair):
    score = fidelity_score(str(synthetic_pair["normal"]), str(synthetic_pair["anomalous"]))
    assert score is not None
    assert score["change_in_target"] == 0.0
    assert score["target_area_ratio"] == 0.0


def test_fidelity_returns_none_when_non_target_is_tiny(synthetic_pair, tmp_path):
    from PIL import Image

    full_mask = np.ones((64, 64), dtype=np.uint8) * 255
    mask_path = tmp_path / "full.png"
    Image.fromarray(full_mask).save(mask_path)
    assert fidelity_score(str(synthetic_pair["normal"]),
                          str(synthetic_pair["anomalous"]),
                          str(mask_path)) is None


def test_ssim_map_has_the_image_shape(synthetic_pair):
    normal = np.asarray(synthetic_pair["normal_array"].astype(np.float64))
    from PIL import Image

    gray = np.asarray(Image.fromarray(synthetic_pair["normal_array"]).convert("L"), dtype=np.float64)
    other = np.asarray(Image.fromarray(synthetic_pair["anomalous_array"]).convert("L"), dtype=np.float64)
    assert ssim_map(gray, other).shape == gray.shape


# -- locality ----------------------------------------------------------------
def test_locality_of_an_identical_pair_is_none(synthetic_pair):
    assert locality(str(synthetic_pair["normal"]), str(synthetic_pair["normal"])) is None


def test_locality_of_a_concentrated_edit(synthetic_pair):
    result = locality(str(synthetic_pair["normal"]), str(synthetic_pair["anomalous"]))
    assert result is not None
    assert result["n_components"] == 1
    assert result["lcc_ratio"] == 1.0
    assert result["border_ratio"] == 0.0


def test_locality_detects_a_border_repaint(synthetic_pair, tmp_path):
    from PIL import Image

    painted = np.asarray(synthetic_pair["normal_array"]).copy()
    painted[:6, :] = 0
    painted[-6:, :] = 0
    painted[:, :6] = 0
    painted[:, -6:] = 0
    path = tmp_path / "painted.png"
    Image.fromarray(painted).save(path)
    result = locality(str(synthetic_pair["normal"]), str(path),
                      LocalityConfig(min_changed_pixels=50))
    assert result is not None
    assert result["border_ratio"] > 0.0


# -- FID / KID ---------------------------------------------------------------
def test_frechet_distance_is_near_zero_for_identical_features():
    rng = np.random.default_rng(0)
    features = rng.normal(size=(50, 8))
    assert frechet_distance(features, features) < 0.5


def test_frechet_distance_grows_with_a_shift():
    rng = np.random.default_rng(0)
    features = rng.normal(size=(50, 8))
    shifted = features + 3.0
    assert frechet_distance(features, shifted) > frechet_distance(features, features)


def test_kid_is_near_zero_for_the_same_distribution():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(80, 8))
    b = rng.normal(size=(80, 8))
    assert abs(kid_mmd(a, b)) < 0.02


def test_kid_is_large_for_a_shifted_distribution():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(80, 8))
    b = rng.normal(size=(80, 8)) + 4.0
    assert kid_mmd(a, b) > 0.1


def test_kid_needs_at_least_two_samples():
    assert np.isnan(kid_mmd(np.zeros((1, 4)), np.zeros((1, 4))))


# -- screening ---------------------------------------------------------------
def test_pass_rates_group_and_count(records_file):
    from clas.utils.io import load_jsonl

    records = load_jsonl(records_file)
    rates = pass_rates(records, "category")
    assert rates["breakfast_box"].n == 2
    assert rates["breakfast_box"].passed == 1
    assert rates["breakfast_box"].rate == pytest.approx(0.5)


def test_pass_rates_reads_the_legacy_judge_field():
    records = [{"category": "x", "judge": {"pass": True}},
               {"category": "x", "judge": {"pass": False}}]
    assert pass_rates(records, "category")["x"].rate == pytest.approx(0.5)


def test_pass_rates_ignores_records_without_a_verdict():
    records = [{"category": "x"}, {"category": "x", "passed": True}]
    assert pass_rates(records, "category")["x"].n == 1


def test_criterion_rates(records_file):
    from clas.utils.io import load_jsonl

    rates = criterion_rates(load_jsonl(records_file))
    assert rates["target_anomaly_present"] == pytest.approx(2 / 3, abs=1e-3)
    assert rates["non_target_parts_preserved"] == pytest.approx(2 / 3, abs=1e-3)


def test_criterion_rates_of_nothing_is_empty():
    assert criterion_rates([{"category": "x"}]) == {}


def test_screening_table_shape(records_file):
    from clas.utils.io import load_jsonl

    table = screening_table(load_jsonl(records_file), "category")
    assert table["group_by"] == "category"
    assert "breakfast_box" in table["by_group"]
    assert "criteria" in table


# -- paired statistics -------------------------------------------------------
def test_paired_wilcoxon_detects_a_consistent_shift():
    a = [0.30 + 0.001 * i for i in range(20)]
    b = [0.20 + 0.001 * i for i in range(20)]
    result = paired_wilcoxon(a, b, metric="psnr")
    assert result.n == 20
    assert result.delta < 0
    assert result.significant


def test_paired_wilcoxon_needs_enough_samples():
    result = paired_wilcoxon([1.0, 2.0], [1.1, 2.1])
    assert np.isnan(result.p_value)


def test_paired_wilcoxon_ignores_nans():
    a = [1.0, 2.0, 3.0, 4.0, 5.0, float("nan")]
    b = [1.1, 2.1, 3.1, 4.1, 5.1, 6.0]
    assert paired_wilcoxon(a, b).n == 5


def test_paired_binary_counts_discordant_pairs():
    a = [True, True, True, False, False]
    b = [False, True, True, False, True]
    result = paired_binary(a, b)
    assert result.both_pass == 2 and result.a_only == 1
    assert result.b_only == 1 and result.both_fail == 1


def test_paired_binary_is_not_significant_without_discordance():
    assert paired_binary([True, True], [True, True]).p_value == 1.0


def test_win_rate_respects_direction():
    a = [1.0, 2.0, 3.0]
    b = [2.0, 1.0, 4.0]
    assert win_rate(a, b, higher_is_better=True) == pytest.approx(2 / 3)
    assert win_rate(a, b, higher_is_better=False) == pytest.approx(1 / 3)


def test_summarise_reports_n_mean_median():
    stats = summarise([1.0, 2.0, 3.0, 4.0])
    assert stats["n"] == 4
    assert stats["mean"] == pytest.approx(2.5)
    assert stats["median"] == pytest.approx(2.5)


def test_summarise_of_nothing_returns_zero_count():
    assert summarise([]) == {"n": 0}


def test_compare_arms_aligns_on_shared_case_ids():
    arm_a = {f"c{i}": {"leak": 0.1 + 0.01 * i} for i in range(10)}
    arm_b = {f"c{i}": {"leak": 0.2 + 0.01 * i} for i in range(10)}
    arm_b["extra"] = {"leak": 9.9}
    rows = compare_arms(arm_a, arm_b, ["leak"], {"leak": False})
    assert rows[0]["n"] == 10
    assert rows[0]["delta"] > 0
