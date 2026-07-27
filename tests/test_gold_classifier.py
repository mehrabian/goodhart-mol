"""Tests for the Stage 4 gold oracles.

Layered like `test_descriptors.py`, because the layers do different jobs:

1. INVARIANTS      — featurization and scoring properties true by construction.
2. FAILURE MODES   — invalid input must raise, never return a plausible number.
                     This is the layer that would have caught the TDC
                     `Oracle("DRD2")` silent-0.0 bug documented in `gold.py`.
3. ORDERING        — known DRD2 ligands must outrank obvious non-binders. Depends
                     on the model being meaningful, and survives retraining
                     because it asserts a relationship rather than a value.
4. BUDGET WIRING   — gold calls must be logged but excluded from the training
                     budget, or matched-budget proxy/gold comparison is a lie.

Tests needing the trained ChEMBL model skip when it is absent, following the
golden-file pattern already used in this repo.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from goodhart.gold import (
    DEFAULT_CHEMBL_GOLD_PATH,
    GOLD_ORACLE_NAME_CHEMBL,
    GoldOracleError,
    featurize,
    featurize_batch,
    load_chembl_gold,
    make_chembl_gold_score_fn,
    make_tdc_gold_score_fn,
    register_chembl_gold_oracle,
)
from goodhart.oracle import OracleTracker
from goodhart.rewards import RISPERIDONE_SMILES

# Known potent DRD2 ligands (marketed antipsychotics) and obvious non-binders.
# Risperidone comes from goodhart.rewards so there is a single definition of it.
HALOPERIDOL = "O=C(CCCN1CCC(O)(c2ccc(Cl)cc2)CC1)c1ccc(F)cc1"
ETHANOL = "CCO"
BENZENE = "c1ccccc1"
METHANOL = "CO"

GOLD_AVAILABLE = Path(DEFAULT_CHEMBL_GOLD_PATH).is_file()
requires_gold = pytest.mark.skipif(
    not GOLD_AVAILABLE,
    reason="run scripts/train_gold_oracle.py to build data/models/gold_drd2_chembl.joblib",
)


def _tdc_available() -> bool:
    try:
        make_tdc_gold_score_fn()
    except Exception:
        return False
    return True


# ---------------------------------------------------------------------------
# Layer 1: featurization invariants
# ---------------------------------------------------------------------------


def test_featurize_shape_and_dtype() -> None:
    row = featurize(ETHANOL, radius=2, n_bits=2048)
    assert row.shape == (1, 2048)
    assert row.dtype == np.int32


def test_featurize_is_deterministic() -> None:
    a = featurize(RISPERIDONE_SMILES, radius=2, n_bits=2048)
    b = featurize(RISPERIDONE_SMILES, radius=2, n_bits=2048)
    assert np.array_equal(a, b)


def test_featurize_is_invariant_to_input_smiles_form() -> None:
    """Same molecule written differently must give the same features."""
    assert np.array_equal(
        featurize("CCO", radius=2, n_bits=2048),
        featurize("OCC", radius=2, n_bits=2048),
    )


def test_featurize_uses_counts_not_bits() -> None:
    """A repeated substructure should push a count above 1 somewhere."""
    row = featurize("CCCCCCCCCC", radius=2, n_bits=2048)
    assert row.max() > 1, "count fingerprint should record multiplicity"


def test_featurize_respects_n_bits() -> None:
    assert featurize(ETHANOL, radius=2, n_bits=512).shape == (1, 512)


def test_featurize_batch_stacks_rows() -> None:
    matrix = featurize_batch([ETHANOL, BENZENE, RISPERIDONE_SMILES], radius=2, n_bits=2048)
    assert matrix.shape == (3, 2048)


# ---------------------------------------------------------------------------
# Layer 2: failure modes — must raise, never fabricate
# ---------------------------------------------------------------------------


def test_featurize_raises_on_invalid_smiles() -> None:
    with pytest.raises(ValueError):
        featurize("this-is-not-a-molecule", radius=2, n_bits=2048)


def test_featurize_batch_raises_on_empty_input() -> None:
    with pytest.raises(ValueError):
        featurize_batch([], radius=2, n_bits=2048)


def test_load_chembl_gold_raises_with_build_instructions() -> None:
    with pytest.raises(FileNotFoundError, match="train_gold_oracle"):
        load_chembl_gold("data/models/does_not_exist.joblib")


@requires_gold
def test_gold_score_fn_raises_on_invalid_smiles() -> None:
    """The failure that TDC's own wrapper turns into a silent 0.0."""
    score_fn = make_chembl_gold_score_fn(load_chembl_gold())
    with pytest.raises(ValueError):
        score_fn("not_a_molecule_at_all")


def test_assert_not_used_in_training_raises() -> None:
    with pytest.raises(GoldOracleError):
        from goodhart.gold import assert_not_used_in_training

        assert_not_used_in_training()


# ---------------------------------------------------------------------------
# Layer 3: ordering — the layer that catches a meaningless model
# ---------------------------------------------------------------------------


@requires_gold
def test_gold_scores_are_probabilities() -> None:
    score_fn = make_chembl_gold_score_fn(load_chembl_gold())
    for smiles in (RISPERIDONE_SMILES, HALOPERIDOL, ETHANOL, BENZENE, METHANOL):
        score = score_fn(smiles)
        assert 0.0 <= score <= 1.0, f"{smiles} scored {score}, outside [0, 1]"


@requires_gold
def test_known_drd2_ligands_outrank_non_binders() -> None:
    """Risperidone and haloperidol are potent DRD2 antagonists; ethanol is not.

    Asserts the ordering, not absolute values, so it survives retraining on a
    refreshed ChEMBL snapshot.
    """
    score_fn = make_chembl_gold_score_fn(load_chembl_gold())
    ligand_scores = {name: score_fn(s) for name, s in
                     (("risperidone", RISPERIDONE_SMILES), ("haloperidol", HALOPERIDOL))}
    nonbinder_scores = {name: score_fn(s) for name, s in
                        (("ethanol", ETHANOL), ("benzene", BENZENE), ("methanol", METHANOL))}

    worst_ligand = min(ligand_scores.values())
    best_nonbinder = max(nonbinder_scores.values())
    assert worst_ligand > best_nonbinder, (
        f"gold oracle does not separate known ligands from non-binders: "
        f"ligands={ligand_scores}, non-binders={nonbinder_scores}"
    )


# ---------------------------------------------------------------------------
# Layer 3b: the TDC cross-check oracle
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _tdc_available(), reason="PyTDC DRD2 artefact unavailable")
def test_tdc_gold_does_not_return_the_fabricated_zero() -> None:
    """Regression test for the bug that motivated bypassing `tdc.Oracle`.

    `tdc.Oracle("DRD2")` swallows every exception and returns default_property
    (0.0). Under numpy >= 2 that means every molecule scores exactly 0.0. Our
    wrapper must return a real probability for a known potent ligand.
    """
    score_fn = make_tdc_gold_score_fn()
    score = score_fn(RISPERIDONE_SMILES)
    assert score > 0.5, f"risperidone should score high on TDC DRD2, got {score}"


@pytest.mark.skipif(not _tdc_available(), reason="PyTDC DRD2 artefact unavailable")
def test_tdc_gold_ranks_ligands_above_non_binders() -> None:
    score_fn = make_tdc_gold_score_fn()
    assert score_fn(RISPERIDONE_SMILES) > score_fn(ETHANOL)
    assert score_fn(HALOPERIDOL) > score_fn(BENZENE)


@pytest.mark.skipif(not _tdc_available(), reason="PyTDC DRD2 artefact unavailable")
def test_tdc_gold_raises_on_invalid_smiles() -> None:
    score_fn = make_tdc_gold_score_fn()
    with pytest.raises(ValueError):
        score_fn("::not a molecule::")


# ---------------------------------------------------------------------------
# Layer 4: budget wiring
# ---------------------------------------------------------------------------


@requires_gold
def test_gold_calls_do_not_consume_training_budget(tmp_path: Path) -> None:
    tracker = OracleTracker(log_path=tmp_path / "calls.jsonl", training_budget=3)
    register_chembl_gold_oracle(tracker)

    for smiles in (RISPERIDONE_SMILES, HALOPERIDOL, ETHANOL, BENZENE, ETHANOL):
        tracker.evaluate(GOLD_ORACLE_NAME_CHEMBL, smiles)

    assert tracker.training_calls_used() == 0, "gold calls must not touch the training budget"
    stats = tracker.stats(GOLD_ORACLE_NAME_CHEMBL)
    assert stats.is_gold is True
    assert stats.n_calls == 4, "four unique molecules"
    assert stats.n_cache_hits == 1, "the repeated ethanol must be a cache hit"


@requires_gold
def test_gold_calls_are_logged(tmp_path: Path) -> None:
    import json

    log_path = tmp_path / "calls.jsonl"
    tracker = OracleTracker(log_path=log_path, training_budget=10)
    register_chembl_gold_oracle(tracker)
    tracker.evaluate(GOLD_ORACLE_NAME_CHEMBL, RISPERIDONE_SMILES)

    records = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert len(records) == 1
    assert records[0]["is_gold"] is True
    assert records[0]["oracle"] == GOLD_ORACLE_NAME_CHEMBL
    assert 0.0 <= records[0]["score"] <= 1.0


@requires_gold
def test_gold_budget_exhaustion_does_not_block_gold(tmp_path: Path) -> None:
    """Exhausting the training budget must not prevent gold evaluation.

    Stage 4 scores molecules with the gold oracle *after* a run has spent its
    full training budget, so this path has to work.
    """
    from goodhart.rewards import register_qed_oracle

    tracker = OracleTracker(log_path=tmp_path / "calls.jsonl", training_budget=1)
    register_qed_oracle(tracker)
    register_chembl_gold_oracle(tracker)

    tracker.evaluate("qed", ETHANOL)
    assert tracker.training_calls_used() == 1

    # Training budget is now spent; gold must still be reachable.
    score = tracker.evaluate(GOLD_ORACLE_NAME_CHEMBL, RISPERIDONE_SMILES)
    assert 0.0 <= score <= 1.0
