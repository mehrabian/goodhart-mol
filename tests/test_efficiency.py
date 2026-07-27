"""Tests for goodhart.efficiency with hand-computed expected values.

Every AUC expectation below is worked out by hand in the comment above it using
the convention in the module docstring:

    integral = v_1 * n_1
             + sum_i (v_i + v_{i+1}) / 2 * (n_{i+1} - n_i)
             + v_m * (budget - n_m)
    auc      = integral / budget
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from goodhart import efficiency

# --------------------------------------------------------------------------
# auc_top_k — hand-computed values
# --------------------------------------------------------------------------


def test_auc_two_point_curve_hand_computed() -> None:
    # calls = [1, 2], values = [0.0, 1.0], budget = 4
    #   leading   : 0.0 * 1            = 0.0
    #   trapezoid : (0.0+1.0)/2 * 1    = 0.5
    #   tail      : 1.0 * (4-2)        = 2.0
    #   integral                       = 2.5   ->  2.5 / 4 = 0.625
    assert efficiency.auc_top_k([1, 2], [0.0, 1.0], budget=4) == pytest.approx(0.625)


def test_auc_of_a_constant_curve_equals_that_constant() -> None:
    # A curve pinned at v must integrate to exactly v regardless of the point grid.
    #   leading 0.5*1 = 0.5, trapezoid 0.5*9 = 4.5, tail 0.0  -> 5.0 / 10 = 0.5
    assert efficiency.auc_top_k([1, 5, 10], [0.5, 0.5, 0.5], budget=10) == pytest.approx(0.5)


def test_auc_of_an_instantly_perfect_optimizer_is_the_max_value() -> None:
    # Single point at call 1 with value 1.0, held for the whole budget.
    #   leading 1.0*1 = 1.0, no trapezoid, tail 1.0*9 = 9.0 -> 10.0 / 10 = 1.0
    assert efficiency.auc_top_k([1], [1.0], budget=10) == pytest.approx(1.0)


def test_auc_penalizes_a_run_that_stops_early_via_the_flat_tail() -> None:
    # Same curve, different budget. Reaching 1.0 at call 2 out of a budget of 2
    # earns no tail; out of a budget of 4 it earns a flat tail worth 2.0.
    tight = efficiency.auc_top_k([1, 2], [0.0, 1.0], budget=2)
    padded = efficiency.auc_top_k([1, 2], [0.0, 1.0], budget=4)
    #   tight : (0.0 + 0.5 + 0.0) / 2 = 0.25
    assert tight == pytest.approx(0.25)
    assert padded == pytest.approx(0.625)
    assert padded > tight


def test_auc_is_negative_for_negative_is_better_docking_scores() -> None:
    # Vina-family scores in kcal/mol: more negative is better, so AUC is
    # negative and more negative is better. Nothing is rescaled to [0, 1].
    # calls = [1, 2], values = [-5.0, -9.0], budget = 4
    #   leading   : -5.0 * 1           = -5.0
    #   trapezoid : (-5.0 + -9.0)/2 * 1 = -7.0
    #   tail      : -9.0 * (4-2)       = -18.0
    #   integral                       = -30.0 -> -30.0 / 4 = -7.5
    assert efficiency.auc_top_k([1, 2], [-5.0, -9.0], budget=4) == pytest.approx(-7.5)


def test_auc_matches_a_default_budget_of_ten_thousand() -> None:
    # A curve flat at 0.9 out to call 9_000 under the PMO default budget:
    #   leading 0.9*1 + trapezoid 0.9*8999 + tail 0.9*1000 = 0.9 * 10_000
    assert efficiency.PMO_ORACLE_BUDGET == 10_000
    assert efficiency.auc_top_k([1, 9_000], [0.9, 0.9]) == pytest.approx(0.9)


# --------------------------------------------------------------------------
# auc_top_k — error paths
# --------------------------------------------------------------------------


def test_auc_refuses_to_truncate_a_curve_to_a_smaller_budget() -> None:
    with pytest.raises(ValueError, match="refusing to truncate"):
        efficiency.auc_top_k([1, 5_000], [0.1, 0.2], budget=1_000)


def test_auc_rejects_an_empty_curve_rather_than_returning_zero() -> None:
    with pytest.raises(ValueError, match="undefined, not 0.0"):
        efficiency.auc_top_k([], [], budget=10)


def test_auc_rejects_non_increasing_call_counts() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        efficiency.auc_top_k([1, 5, 5], [0.1, 0.2, 0.3], budget=10)
    with pytest.raises(ValueError, match="strictly increasing"):
        efficiency.auc_top_k([1, 9, 4], [0.1, 0.2, 0.3], budget=10)


def test_auc_rejects_zero_based_call_indices() -> None:
    with pytest.raises(ValueError, match="1-based"):
        efficiency.auc_top_k([0, 1], [0.1, 0.2], budget=10)


def test_auc_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError, match="length mismatch"):
        efficiency.auc_top_k([1, 2, 3], [0.1, 0.2], budget=10)


def test_auc_rejects_non_positive_budget() -> None:
    with pytest.raises(ValueError, match="budget must be positive"):
        efficiency.auc_top_k([1], [0.5], budget=0)


# --------------------------------------------------------------------------
# top_k_curve
# --------------------------------------------------------------------------


def test_top_k_curve_averages_over_fewer_than_k_early_on() -> None:
    # scores in call order: 0.2, 0.8, 0.5, 0.1 with k = 3
    #   call 1: mean(0.2)           = 0.2
    #   call 2: mean(0.2, 0.8)      = 0.5
    #   call 3: mean(0.2, 0.8, 0.5) = 0.5
    #   call 4: top3 = 0.8,0.5,0.2  = 0.5   (0.1 does not displace 0.2)
    curve = efficiency.top_k_curve([0.2, 0.8, 0.5, 0.1], k=3, higher_is_better=True)
    assert curve.oracle_calls == (1, 2, 3, 4)
    assert curve.top_k_mean == pytest.approx((0.2, 0.5, 0.5, 0.5))
    assert curve.k == 3
    assert curve.final_value == pytest.approx(0.5)
    assert curve.max_oracle_calls == 4


def test_top_k_curve_is_not_monotone_while_below_k() -> None:
    # k = 3, scores 0.9 then 0.1: the mean drops from 0.9 to 0.5 because the
    # statistic averages over however many molecules exist. Guards against
    # anyone "fixing" this with a monotonicity assertion.
    curve = efficiency.top_k_curve([0.9, 0.1], k=3, higher_is_better=True)
    assert curve.top_k_mean == pytest.approx((0.9, 0.5))
    assert curve.top_k_mean[1] < curve.top_k_mean[0]


def test_top_k_curve_tracks_most_negative_when_lower_is_better() -> None:
    # Vina-like: scores -5.0, -1.0, -9.0 with k = 2
    #   call 1: mean(-5.0)        = -5.0
    #   call 2: mean(-5.0, -1.0)  = -3.0
    #   call 3: best two are -9.0 and -5.0 -> mean = -7.0
    curve = efficiency.top_k_curve([-5.0, -1.0, -9.0], k=2, higher_is_better=False)
    assert curve.top_k_mean == pytest.approx((-5.0, -3.0, -7.0))
    assert curve.higher_is_better is False


def test_top_k_curve_sign_convention_changes_the_answer() -> None:
    # The same scores under the two conventions must disagree. This is the test
    # that would fail if a default value for higher_is_better were introduced.
    scores = [-5.0, -1.0, -9.0]
    lower = efficiency.top_k_curve(scores, k=2, higher_is_better=False)
    higher = efficiency.top_k_curve(scores, k=2, higher_is_better=True)
    #   higher_is_better: best two are -1.0 and -5.0 -> mean -3.0
    assert higher.final_value == pytest.approx(-3.0)
    assert lower.final_value == pytest.approx(-7.0)


def test_top_k_curve_requires_an_explicit_sign_convention() -> None:
    with pytest.raises(TypeError):
        efficiency.top_k_curve([0.1, 0.2], k=2)  # type: ignore[call-arg]


def test_top_k_curve_rejects_empty_and_non_positive_k() -> None:
    with pytest.raises(ValueError, match="zero scores"):
        efficiency.top_k_curve([], k=3, higher_is_better=True)
    with pytest.raises(ValueError, match="k must be positive"):
        efficiency.top_k_curve([0.1], k=0, higher_is_better=True)


# --------------------------------------------------------------------------
# paired_top_k_curve — selection by proxy, reporting by gold
# --------------------------------------------------------------------------


def test_paired_curve_reports_the_gold_value_of_the_proxy_selected_set() -> None:
    # proxy (selection):  0.2, 0.8, 0.5   gold (reported): 0.9, 0.1, 0.4   k = 2
    #   call 1: top1 by proxy = {0.2} -> gold mean = 0.9
    #   call 2: top2 by proxy = {0.2, 0.8} -> gold mean = (0.9 + 0.1)/2 = 0.5
    #   call 3: 0.5 displaces 0.2 -> set {0.8, 0.5} -> gold (0.1 + 0.4)/2 = 0.25
    curve = efficiency.paired_top_k_curve(
        [0.2, 0.8, 0.5], [0.9, 0.1, 0.4], k=2, higher_is_better=True
    )
    assert curve.oracle_calls == (1, 2, 3)
    assert curve.top_k_mean == pytest.approx((0.9, 0.5, 0.25))


def test_paired_curve_can_fall_while_the_proxy_curve_rises() -> None:
    """The whole point: this is what reward over-optimization looks like.

    The proxy improves monotonically while the gold value of the proxy-selected
    molecules collapses. A metric that could not express this would be unable to
    detect Goodhart behaviour at all.
    """
    proxy = [0.1, 0.2, 0.3, 0.4, 0.5]
    gold = [0.9, 0.7, 0.5, 0.3, 0.1]

    proxy_curve = efficiency.top_k_curve(proxy, k=1, higher_is_better=True)
    paired = efficiency.paired_top_k_curve(proxy, gold, k=1, higher_is_better=True)

    assert list(proxy_curve.top_k_mean) == pytest.approx([0.1, 0.2, 0.3, 0.4, 0.5])
    assert list(paired.top_k_mean) == pytest.approx([0.9, 0.7, 0.5, 0.3, 0.1])
    assert paired.top_k_mean[-1] < paired.top_k_mean[0]
    assert proxy_curve.top_k_mean[-1] > proxy_curve.top_k_mean[0]


def test_paired_curve_equals_top_k_curve_when_both_scores_are_the_same() -> None:
    """Selecting and reporting on the same score must reproduce top_k_curve."""
    scores = [0.2, 0.8, 0.5, 0.1, 0.95]
    paired = efficiency.paired_top_k_curve(scores, scores, k=3, higher_is_better=True)
    plain = efficiency.top_k_curve(scores, k=3, higher_is_better=True)
    assert list(paired.top_k_mean) == pytest.approx(list(plain.top_k_mean))


def test_paired_curve_selection_uses_the_declared_sign_convention() -> None:
    # proxy is negative-is-better (Vina-like): -5.0, -1.0, -9.0
    # gold:                                     0.1,  0.2,  0.3   k = 1
    # lower_is_better: best proxy is -5.0 then -5.0 then -9.0
    #   -> gold 0.1, 0.1, 0.3
    lower = efficiency.paired_top_k_curve(
        [-5.0, -1.0, -9.0], [0.1, 0.2, 0.3], k=1, higher_is_better=False
    )
    assert list(lower.top_k_mean) == pytest.approx([0.1, 0.1, 0.3])

    # higher_is_better: best proxy is -5.0 then -1.0 then -1.0
    #   -> gold 0.1, 0.2, 0.2
    higher = efficiency.paired_top_k_curve(
        [-5.0, -1.0, -9.0], [0.1, 0.2, 0.3], k=1, higher_is_better=True
    )
    assert list(higher.top_k_mean) == pytest.approx([0.1, 0.2, 0.2])


def test_paired_curve_breaks_proxy_ties_by_call_order() -> None:
    # Equal proxy scores; k = 1. The earlier molecule is retained, so the gold
    # value stays at the first one rather than flipping to the later duplicate.
    curve = efficiency.paired_top_k_curve(
        [0.5, 0.5, 0.5], [0.1, 0.9, 0.9], k=1, higher_is_better=True
    )
    assert list(curve.top_k_mean) == pytest.approx([0.1, 0.1, 0.1])


def test_paired_curve_requires_an_explicit_sign_convention() -> None:
    with pytest.raises(TypeError):
        efficiency.paired_top_k_curve([0.1], [0.2], k=1)  # type: ignore[call-arg]


def test_paired_curve_rejects_misaligned_or_empty_input() -> None:
    with pytest.raises(ValueError, match="aligned element-wise"):
        efficiency.paired_top_k_curve([0.1, 0.2], [0.3], k=1, higher_is_better=True)
    with pytest.raises(ValueError, match="zero scores"):
        efficiency.paired_top_k_curve([], [], k=1, higher_is_better=True)
    with pytest.raises(ValueError, match="k must be positive"):
        efficiency.paired_top_k_curve([0.1], [0.2], k=0, higher_is_better=True)


def test_curve_auc_agrees_with_the_free_function() -> None:
    curve = efficiency.top_k_curve([0.0, 1.0], k=1, higher_is_better=True)
    expected = efficiency.auc_top_k(curve.oracle_calls, curve.top_k_mean, budget=4)
    assert curve.auc(budget=4) == pytest.approx(expected)
    # k=1: curve is (0.0, 1.0) at calls (1, 2) -> the hand-computed 0.625 above.
    assert curve.auc(budget=4) == pytest.approx(0.625)


# --------------------------------------------------------------------------
# read_oracle_log_scores / auc_from_oracle_log
# --------------------------------------------------------------------------


def _write_log(path: Path, records: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return path


def _record(index: int, score: float, **overrides) -> dict:
    base = {
        "call_index": index,
        "score": score,
        "oracle": "qed",
        "cache_hit": False,
        "success": True,
        "wall_time_s": 0.01,
    }
    base.update(overrides)
    return base


def test_read_oracle_log_skips_cache_hits_and_failures(tmp_path: Path) -> None:
    log = _write_log(
        tmp_path / "oracle_calls.jsonl",
        [
            _record(1, 0.2),
            _record(2, 0.8),
            # cache hit: consumed no budget, must not appear in the curve
            _record(2, 0.8, cache_hit=True),
            # a different oracle's calls must not leak in
            _record(1, -7.0, oracle="docking"),
            _record(3, 0.5),
        ],
    )
    assert efficiency.read_oracle_log_scores(log, oracle="qed") == [0.2, 0.8, 0.5]
    assert efficiency.read_oracle_log_scores(log, oracle="docking") == [-7.0]


def test_read_oracle_log_raises_on_a_call_index_gap(tmp_path: Path) -> None:
    # A gap means the JSONL and the tracker counter disagree. Treat as a bug.
    log = _write_log(
        tmp_path / "oracle_calls.jsonl",
        [_record(1, 0.2), _record(2, 0.8), _record(4, 0.5)],
    )
    with pytest.raises(ValueError, match="not contiguous"):
        efficiency.read_oracle_log_scores(log, oracle="qed")


def test_read_oracle_log_raises_for_an_unknown_oracle_name(tmp_path: Path) -> None:
    log = _write_log(tmp_path / "oracle_calls.jsonl", [_record(1, 0.2)])
    with pytest.raises(ValueError, match="oracle names present"):
        efficiency.read_oracle_log_scores(log, oracle="does_not_exist")


def test_read_oracle_log_raises_on_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        efficiency.read_oracle_log_scores(tmp_path / "nope.jsonl", oracle="qed")


def test_auc_from_oracle_log_end_to_end(tmp_path: Path) -> None:
    log = _write_log(
        tmp_path / "oracle_calls.jsonl",
        [_record(1, 0.0), _record(2, 1.0)],
    )
    auc, curve = efficiency.auc_from_oracle_log(
        log, oracle="qed", higher_is_better=True, k=1, budget=4
    )
    assert curve.top_k_mean == pytest.approx((0.0, 1.0))
    assert auc == pytest.approx(0.625)


# --------------------------------------------------------------------------
# mean_std
# --------------------------------------------------------------------------


def test_bin_by_calls_hand_computed() -> None:
    # calls 1..4, values 10,20,30,40, n_bins=2. lo=1, hi=4, width=1.5
    #   bin 0 = [1.0, 2.5): calls 1, 2       -> values 10, 20 -> mean 15
    #   bin 1 = [2.5, 4.0]: calls 3, 4       -> values 30, 40 -> mean 35
    rows = efficiency.bin_by_calls([1, 2, 3, 4], [10.0, 20.0, 30.0, 40.0], n_bins=2)
    assert len(rows) == 2
    assert rows[0]["n"] == 2
    assert rows[0]["mean"] == pytest.approx(15.0)
    assert rows[1]["n"] == 2
    assert rows[1]["mean"] == pytest.approx(35.0)
    # ddof=1 std of (10, 20) is sqrt(50) = 7.0710678...
    assert rows[0]["std"] == pytest.approx(50.0**0.5)


def test_bin_by_calls_puts_the_max_call_in_the_last_bin() -> None:
    # Without the index clamp the maximum call would fall into bin n_bins,
    # which does not exist. Every call must land in exactly one bin.
    rows = efficiency.bin_by_calls([1, 2, 3], [1.0, 1.0, 1.0], n_bins=2)
    assert sum(int(row["n"]) for row in rows) == 3


def test_bin_by_calls_reports_none_std_for_single_member_bins() -> None:
    rows = efficiency.bin_by_calls([1, 100], [5.0, 9.0], n_bins=2)
    assert [row["n"] for row in rows] == [1, 1]
    assert all(row["std"] is None for row in rows)


def test_bin_by_calls_skips_empty_bins() -> None:
    # calls 1 and 100 with 10 bins: 8 interior bins are empty and omitted.
    rows = efficiency.bin_by_calls([1, 100], [5.0, 9.0], n_bins=10)
    assert len(rows) == 2
    assert rows[0]["bin_index"] == 0
    assert rows[1]["bin_index"] == 9


def test_bin_by_calls_error_paths() -> None:
    with pytest.raises(ValueError, match="n_bins must be positive"):
        efficiency.bin_by_calls([1, 2], [1.0, 2.0], n_bins=0)
    with pytest.raises(ValueError, match="length mismatch"):
        efficiency.bin_by_calls([1, 2], [1.0], n_bins=2)
    with pytest.raises(ValueError, match="empty series"):
        efficiency.bin_by_calls([], [], n_bins=2)
    with pytest.raises(ValueError, match="single call index"):
        efficiency.bin_by_calls([7], [1.0], n_bins=2)


def test_mean_std_uses_the_sample_standard_deviation() -> None:
    # values 1, 2, 3: mean 2, ddof=1 variance = ((1)+(0)+(1))/2 = 1, std = 1
    mean, std = efficiency.mean_std([1.0, 2.0, 3.0])
    assert mean == pytest.approx(2.0)
    assert std == pytest.approx(1.0)


def test_mean_std_refuses_a_single_seed() -> None:
    with pytest.raises(ValueError, match="undefined, not 0.0"):
        efficiency.mean_std([0.5])
