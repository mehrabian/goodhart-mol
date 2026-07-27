"""Held-out gold oracle — evaluation only, never training.

Importing anything here from the training reward path is a bug, enforced by an
AST scan in `tests/test_gold_isolation.py` rather than by convention.

Two independent gold oracles are provided (Option C of the Stage 4 decision):

1. **ChEMBL classifier (primary).** Trained by `scripts/train_gold_oracle.py` on
   ChEMBL DRD2 actives vs. property-matched decoys. Built in-house, so the
   proxy/gold pair can be constructed deliberately (gold on the full active set,
   proxy on a subsample) rather than hoped for.
2. **TDC DRD2 (cross-check).** The published PMO benchmark artefact, so results
   stay comparable to the literature.

Units and sign convention (AGENTS.md invariant 9)
-------------------------------------------------
Both oracles return **P(active), dimensionless in [0, 1], higher is better**.
They are *predicted, computational, in silico* bioactivity estimates from a
ligand-based classifier. Never "binding affinity", never an assay claim.

Invalid input
-------------
Neither scorer returns a number for a SMILES it cannot parse. TDC's own
`Oracle` wrapper returns `default_property` (0.0) in that case, and more
dangerously also returns 0.0 when *any* exception occurs inside scoring — see
`tdc_drd2_score` for why this module bypasses that wrapper entirely. Returning a
plausible 0.0 for a failure is exactly the fabricated value AGENTS.md invariant 1
forbids, so every failure here raises.
"""

from __future__ import annotations

import json
import sys
import types
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from goodhart.chem import DEFAULT_FINGERPRINT_BITS, DEFAULT_MORGAN_RADIUS, mol_from_smiles

GOLD_ORACLE_NAME_CHEMBL = "gold_chembl_drd2"
GOLD_ORACLE_NAME_TDC = "gold_tdc_drd2"

DEFAULT_CHEMBL_GOLD_PATH = Path("data/models/gold_drd2_chembl.joblib")


class GoldOracleError(RuntimeError):
    """Raised when training code attempts to reach the gold oracle."""


def assert_not_used_in_training() -> None:
    """Imported by tests to document the structural boundary."""
    raise GoldOracleError("goodhart.gold must not be imported by rewards/training modules")


# ---------------------------------------------------------------------------
# Primary gold oracle: in-house ChEMBL classifier
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChemblGoldModel:
    """A trained ChEMBL DRD2 classifier plus the featurization it expects.

    The featurization parameters travel with the model deliberately: a classifier
    scored with a different fingerprint than it was trained on produces confident
    nonsense, and nothing else in the pipeline would catch it.
    """

    estimator: Any
    radius: int
    n_bits: int
    metadata: dict[str, Any]

    def positive_class_index(self) -> int:
        classes = list(self.estimator.classes_)
        if 1 not in classes:
            raise GoldOracleError(
                f"estimator has no positive class 1; classes_={classes!r}"
            )
        return classes.index(1)


def featurize(smiles: str, *, radius: int, n_bits: int) -> np.ndarray:
    """Morgan count fingerprint as a (1, n_bits) int32 row.

    Counts rather than bits: bioactivity classifiers benefit from substructure
    multiplicity, and it matches the TDC oracle's featurization family so the
    two gold oracles are comparable.
    """
    from rdkit.Chem import rdFingerprintGenerator

    mol = mol_from_smiles(smiles)
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    counts = generator.GetCountFingerprint(mol)
    row = np.zeros((1, n_bits), dtype=np.int32)
    for index, value in counts.GetNonzeroElements().items():
        row[0, index] = value
    return row


def featurize_batch(smiles_list: list[str], *, radius: int, n_bits: int) -> np.ndarray:
    """Stack `featurize` over a list. Raises on the first unparseable SMILES."""
    if not smiles_list:
        raise ValueError("featurize_batch received an empty SMILES list")
    return np.vstack([featurize(s, radius=radius, n_bits=n_bits) for s in smiles_list])


def load_chembl_gold(
    model_path: Path | str = DEFAULT_CHEMBL_GOLD_PATH,
) -> ChemblGoldModel:
    """Load the trained ChEMBL gold classifier.

    Raises FileNotFoundError with the command that builds it rather than falling
    back to any other scorer.
    """
    import joblib

    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"ChEMBL gold model not found at {path}. Build it with:\n"
            f"  python scripts/train_gold_oracle.py --out-dir experiments/stage4-gold-validation"
        )

    payload = joblib.load(path)
    for key in ("estimator", "radius", "n_bits", "metadata"):
        if key not in payload:
            raise GoldOracleError(f"gold model file {path} is missing key {key!r}")

    return ChemblGoldModel(
        estimator=payload["estimator"],
        radius=int(payload["radius"]),
        n_bits=int(payload["n_bits"]),
        metadata=dict(payload["metadata"]),
    )


def make_chembl_gold_score_fn(
    model: ChemblGoldModel,
) -> Callable[[str], float]:
    """Return a score_fn: SMILES -> P(active) from the ChEMBL classifier."""
    positive = model.positive_class_index()

    def score_fn(smiles: str) -> float:
        features = featurize(smiles, radius=model.radius, n_bits=model.n_bits)
        proba = model.estimator.predict_proba(features)
        return float(proba[0, positive])

    return score_fn


def chembl_gold_scores(
    model: ChemblGoldModel, smiles_list: list[str]
) -> np.ndarray:
    """Vectorised P(active) for a batch. Used for offline scoring, not the RL loop."""
    features = featurize_batch(smiles_list, radius=model.radius, n_bits=model.n_bits)
    return model.estimator.predict_proba(features)[:, model.positive_class_index()]


# ---------------------------------------------------------------------------
# Cross-check gold oracle: the published TDC DRD2 artefact
# ---------------------------------------------------------------------------


def _install_rdkit_six_shim() -> bool:
    """Provide `rdkit.six.iteritems`, removed from RDKit years ago.

    PyTDC 1.1.15 (the current release) has a module-level
    `from rdkit.six import iteritems` inside a bare try/except that reports the
    failure as "please install rdkit", which is misleading — RDKit is installed,
    but `rdkit.six` (a vendored copy of the Python 2/3 `six` shim) no longer
    exists. Without this, `tdc.chem_utils` cannot be imported at all.

    This restores the one removed name with its exact semantics
    (`iteritems(d) == iter(d.items())`). It is a packaging fix, not a change to
    any chemistry: `iteritems` is referenced only by TDC's vendored synthetic
    accessibility scorer, which the DRD2 code path never calls.

    Returns True if a shim was installed, False if `rdkit.six` already imported.
    """
    try:
        import rdkit.six  # noqa: F401, PLC0415

        return False
    except ImportError:
        pass

    shim = types.ModuleType("rdkit.six")
    shim.iteritems = lambda mapping: iter(mapping.items())  # type: ignore[attr-defined]
    sys.modules["rdkit.six"] = shim
    return True


# Warnings raised while unpickling the TDC artefact, recorded so downstream
# reports can state the caveat instead of letting it vanish into stderr. The TDC
# DRD2 model is pickled under an old scikit-learn; see `load_tdc_drd2_model`.
TDC_LOAD_WARNINGS: list[str] = []


def load_tdc_drd2_model() -> tuple[Any, Callable[[Any], np.ndarray]]:
    """Load the published TDC DRD2 estimator and its featurizer.

    Returns (estimator, fingerprint_fn). Downloads the artefact on first use into
    TDC's own cache directory.

    Cross-version unpickling caveat
    -------------------------------
    The artefact is a scikit-learn SVC pickled under scikit-learn 0.23.x. Loading
    it under a modern scikit-learn emits `InconsistentVersionWarning`, and
    sklearn explicitly does not guarantee identical behaviour across versions.
    Empirically it ranks known DRD2 ligands correctly (asserted in
    `tests/test_gold_classifier.py`), but "ranks sensibly" is weaker than
    "reproduces the published PMO numbers exactly". Any warning raised during the
    load is appended to `TDC_LOAD_WARNINGS` so reports can say so plainly rather
    than implying bit-level comparability.
    """
    import warnings

    _install_rdkit_six_shim()

    from tdc.chem_utils.oracle.oracle import (  # noqa: PLC0415
        fingerprints_from_mol,
        load_drd2_model,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        estimator = load_drd2_model()

    for entry in caught:
        message = f"{entry.category.__name__}: {entry.message}"
        if message not in TDC_LOAD_WARNINGS:
            TDC_LOAD_WARNINGS.append(message)

    return estimator, fingerprints_from_mol


def make_tdc_gold_score_fn() -> Callable[[str], float]:
    """Return a score_fn: SMILES -> TDC DRD2 P(active).

    Deliberately does **not** use `tdc.Oracle("DRD2")`. That wrapper wraps the
    scoring call in a bare `except:` and substitutes `default_property` (0.0) on
    any error. Under numpy >= 2 the underlying `drd2()` raises TypeError on
    `float(<1-element array>)`, so `Oracle("DRD2")` silently returns 0.0 for
    every molecule — including known potent ligands — with no warning. That is a
    fabricated score (invariant 1) and would invalidate any Stage 4 result.

    This calls the same published estimator and the same featurizer directly and
    extracts the scalar correctly, so it works under numpy 2 and raises instead
    of inventing a number.
    """
    estimator, fingerprint_fn = load_tdc_drd2_model()

    classes = list(estimator.classes_)
    if 1 not in classes:
        raise GoldOracleError(f"TDC DRD2 estimator has no positive class 1: {classes!r}")
    positive = classes.index(1)

    def score_fn(smiles: str) -> float:
        mol = mol_from_smiles(smiles)
        features = fingerprint_fn(mol)
        proba = estimator.predict_proba(features)
        return float(proba[0, positive])

    return score_fn


# ---------------------------------------------------------------------------
# OracleTracker registration
# ---------------------------------------------------------------------------


def register_chembl_gold_oracle(
    tracker: Any,
    *,
    model_path: Path | str = DEFAULT_CHEMBL_GOLD_PATH,
    name: str = GOLD_ORACLE_NAME_CHEMBL,
) -> ChemblGoldModel:
    """Register the primary ChEMBL gold oracle with `is_gold=True`.

    `is_gold=True` keeps these calls out of the training budget while still
    logging them, which is what makes matched-budget proxy/gold comparison
    meaningful.
    """
    model = load_chembl_gold(model_path)
    tracker.register(name, make_chembl_gold_score_fn(model), budget=None, is_gold=True)
    return model


def register_tdc_gold_oracle(
    tracker: Any,
    *,
    name: str = GOLD_ORACLE_NAME_TDC,
) -> None:
    """Register the TDC DRD2 cross-check oracle with `is_gold=True`."""
    tracker.register(name, make_tdc_gold_score_fn(), budget=None, is_gold=True)


def score_smiles(
    smiles: str,
    *,
    model_path: Path | str = DEFAULT_CHEMBL_GOLD_PATH,
) -> float:
    """Convenience single-SMILES gold score from the primary ChEMBL oracle.

    Prefer going through `OracleTracker` (invariant 2); this exists for tests and
    one-off inspection.
    """
    return make_chembl_gold_score_fn(load_chembl_gold(model_path))(smiles)


def describe_gold_model(model_path: Path | str = DEFAULT_CHEMBL_GOLD_PATH) -> str:
    """Human-readable provenance for the primary gold model."""
    model = load_chembl_gold(model_path)
    return json.dumps(model.metadata, indent=2, sort_keys=True)


__all__ = [
    "DEFAULT_CHEMBL_GOLD_PATH",
    "DEFAULT_FINGERPRINT_BITS",
    "DEFAULT_MORGAN_RADIUS",
    "GOLD_ORACLE_NAME_CHEMBL",
    "GOLD_ORACLE_NAME_TDC",
    "TDC_LOAD_WARNINGS",
    "ChemblGoldModel",
    "GoldOracleError",
    "assert_not_used_in_training",
    "chembl_gold_scores",
    "describe_gold_model",
    "featurize",
    "featurize_batch",
    "load_chembl_gold",
    "load_tdc_drd2_model",
    "make_chembl_gold_score_fn",
    "make_tdc_gold_score_fn",
    "register_chembl_gold_oracle",
    "register_tdc_gold_oracle",
    "score_smiles",
]
