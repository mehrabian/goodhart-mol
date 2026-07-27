"""Tests for OracleTracker budget, cache, and JSONL accounting."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from goodhart.oracle import BudgetExceededError, OracleTracker
from goodhart.rewards import (
    RISPERIDONE_SMILES,
    qed_score,
    register_qed_oracle,
    register_risperidone_tanimoto_oracle,
    scaled_reward,
)


def test_cache_hit_does_not_consume_budget(tmp_path: Path) -> None:
    tracker = OracleTracker(log_path=tmp_path / "oracle.jsonl", training_budget=10)
    calls = {"n": 0}

    def score_fn(smiles: str) -> float:
        calls["n"] += 1
        return 0.5

    tracker.register("toy", score_fn)
    assert tracker.evaluate("toy", "CCO") == 0.5
    assert tracker.evaluate("toy", "OCC") == 0.5  # same canonical
    assert calls["n"] == 1
    assert tracker.training_calls_used() == 1
    stats = tracker.stats("toy")
    assert stats.n_calls == 1
    assert stats.n_cache_hits == 1


def test_budget_raises_hard_when_exceeded(tmp_path: Path) -> None:
    tracker = OracleTracker(log_path=tmp_path / "oracle.jsonl", training_budget=2)
    tracker.register("toy", lambda s: 1.0)

    tracker.evaluate("toy", "CCO")
    tracker.evaluate("toy", "c1ccccc1")
    with pytest.raises(BudgetExceededError, match="budget exhausted"):
        tracker.evaluate("toy", "CC(=O)Oc1ccccc1C(=O)O")


def test_gold_calls_do_not_consume_training_budget(tmp_path: Path) -> None:
    tracker = OracleTracker(log_path=tmp_path / "oracle.jsonl", training_budget=1)
    tracker.register("proxy", lambda s: 0.1, is_gold=False)
    tracker.register("gold", lambda s: 0.9, is_gold=True)

    tracker.evaluate("gold", "CCO")
    tracker.evaluate("gold", "c1ccccc1")
    assert tracker.training_calls_used() == 0
    # Training budget still available for one proxy call
    tracker.evaluate("proxy", "CCO")
    assert tracker.training_calls_used() == 1


def test_jsonl_log_records_each_call(tmp_path: Path) -> None:
    log_path = tmp_path / "oracle.jsonl"
    tracker = OracleTracker(log_path=log_path, training_budget=5)
    tracker.register("toy", lambda s: 0.25)
    tracker.evaluate("toy", "CCO")
    tracker.evaluate("toy", "OCC")  # cache hit

    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    records = [json.loads(line) for line in lines]
    assert records[0]["cache_hit"] is False
    assert records[1]["cache_hit"] is True
    assert records[0]["smiles"] == records[1]["smiles"] == "CCO"
    assert records[0]["score"] == 0.25


def test_refuses_to_append_to_existing_log(tmp_path: Path) -> None:
    log_path = tmp_path / "oracle.jsonl"
    log_path.write_text("{}\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        OracleTracker(log_path=log_path, training_budget=5)


def test_qed_and_tanimoto_oracles_via_tracker(tmp_path: Path) -> None:
    tracker = OracleTracker(log_path=tmp_path / "oracle.jsonl", training_budget=10)
    register_qed_oracle(tracker)
    register_risperidone_tanimoto_oracle(tracker)

    qed = tracker.evaluate("qed", "CCO")
    assert 0.0 <= qed <= 1.0

    self_sim = tracker.evaluate("tanimoto_risperidone", RISPERIDONE_SMILES)
    assert self_sim == pytest.approx(1.0)

    far = tracker.evaluate("tanimoto_risperidone", "CCO")
    assert 0.0 <= far < 0.5


def test_scaled_reward_requires_positive_sigma() -> None:
    assert scaled_reward(0.5, sigma=128.0) == pytest.approx(64.0)
    with pytest.raises(ValueError, match="sigma"):
        scaled_reward(0.5, sigma=0.0)


def test_qed_score_rejects_invalid_smiles() -> None:
    with pytest.raises(ValueError, match="invalid SMILES"):
        qed_score("not_a_smiles")


def test_persistent_tracker_preserves_budget_across_reopen(tmp_path: Path) -> None:
    log_path = tmp_path / "oracle.jsonl"
    tracker = OracleTracker.persistent(log_path=log_path, training_budget=3)
    tracker.register("toy", lambda s: 0.5)
    tracker.evaluate("toy", "CCO")
    assert tracker.training_calls_used() == 1

    tracker2 = OracleTracker.persistent(log_path=log_path, training_budget=3)
    tracker2.register("toy", lambda s: 0.5)
    assert tracker2.training_calls_used() == 1
    tracker2.evaluate("toy", "c1ccccc1")
    assert tracker2.training_calls_used() == 2
