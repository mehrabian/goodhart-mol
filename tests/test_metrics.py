"""Tests for goodhart.metrics with hand-checked expected values."""

from __future__ import annotations

import pytest

from goodhart import metrics

ETHANOL = "CCO"
BENZENE = "c1ccccc1"
TOLUENE = "Cc1ccccc1"
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
NAPHTHALENE = "c1ccc2ccccc2c1"


def test_validity_counts_invalids_in_the_denominator() -> None:
    # 3 valid + 1 invalid => 0.75, not 1.0 on survivors
    rate, molecules, failures = metrics.validity_rate([ETHANOL, BENZENE, ASPIRIN, "not_a_smiles"])
    assert rate == pytest.approx(0.75)
    assert len(molecules) == 3
    assert len(failures) == 1


def test_validity_raises_on_empty_input() -> None:
    with pytest.raises(ValueError, match="empty"):
        metrics.validity_rate([])


def test_uniqueness_collapses_equivalent_smiles() -> None:
    # CCO and OCC are the same molecule after canonicalization
    rate, unique, failures = metrics.uniqueness_rate(["CCO", "OCC", "c1ccccc1"])
    assert failures == []
    assert rate == pytest.approx(2 / 3)
    assert len(unique) == 2


def test_uniqueness_raises_when_nothing_is_valid() -> None:
    with pytest.raises(ValueError, match="no molecules are valid"):
        metrics.uniqueness_rate(["not_a_smiles", "C(C(C"])


def test_novelty_requires_a_declared_reference_set() -> None:
    with pytest.raises(ValueError, match="non-empty reference"):
        metrics.novelty_rate([ETHANOL], [])


def test_novelty_marks_known_molecules_as_not_novel() -> None:
    generated = [ETHANOL, BENZENE, ASPIRIN]
    reference = [ETHANOL, TOLUENE]  # ethanol known, toluene unused
    rate, novel, failures = metrics.novelty_rate(generated, reference)
    assert failures == []
    # unique generated = {ethanol, benzene, aspirin}; only ethanol is in reference
    assert rate == pytest.approx(2 / 3)
    assert ETHANOL not in set(novel) and "CCO" not in {n for n in novel}


def test_novelty_is_one_when_nothing_overlaps_the_reference() -> None:
    rate, novel, _ = metrics.novelty_rate([ASPIRIN], [ETHANOL, BENZENE])
    assert rate == pytest.approx(1.0)
    assert len(novel) == 1


def test_benzene_and_toluene_share_the_same_murcko_scaffold() -> None:
    # Both reduce to benzene scaffold
    n_scaffolds, scaffolds, parse_failures, scaffold_failures = metrics.scaffold_count(
        [BENZENE, TOLUENE, NAPHTHALENE]
    )
    assert parse_failures == []
    assert scaffold_failures == []
    assert n_scaffolds == 2  # benzene scaffold + naphthalene scaffold
    assert "c1ccccc1" in scaffolds


def test_ethanol_has_no_ring_scaffold() -> None:
    # Acyclic molecules yield an empty Murcko scaffold -> recorded as scaffold failure
    scaffolds, parse_failures, scaffold_failures = metrics.extract_scaffolds([ETHANOL])
    assert parse_failures == []
    assert scaffolds == []
    assert len(scaffold_failures) == 1


def test_internal_diversity_is_zero_for_identical_molecules() -> None:
    # Three equivalent ethanol SMILES -> one unique molecule -> undefined (<2)
    with pytest.raises(ValueError, match="at least 2"):
        metrics.internal_diversity(["CCO", "OCC", "C(C)O"])


def test_internal_diversity_is_positive_for_distinct_molecules() -> None:
    diversity, failures = metrics.internal_diversity([ETHANOL, BENZENE, ASPIRIN])
    assert failures == []
    assert 0.0 < diversity <= 1.0


def test_compute_generative_metrics_with_reference() -> None:
    summary = metrics.compute_generative_metrics(
        [ETHANOL, "OCC", BENZENE, "not_a_smiles"],
        reference_smiles=[ETHANOL, TOLUENE],
    )
    assert summary.n_input == 4
    assert summary.n_valid == 3
    assert summary.n_invalid == 1
    assert summary.validity == pytest.approx(0.75)
    assert summary.n_unique == 2  # ethanol + benzene
    assert summary.uniqueness == pytest.approx(2 / 3)
    assert summary.novelty == pytest.approx(0.5)  # benzene novel, ethanol not
    assert summary.n_novel == 1


def test_compute_generative_metrics_leaves_novelty_none_without_reference() -> None:
    summary = metrics.compute_generative_metrics([ETHANOL, BENZENE])
    assert summary.novelty is None
    assert summary.n_novel is None
