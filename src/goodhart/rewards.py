"""Cheap reward functions for Stage 2. All scoring goes through OracleTracker.

Risperidone SMILES is the co-crystal ligand from PDB 6CM4 (DRD2).
Units:
  QED — dimensionless 0-1, higher is better
  Tanimoto — dimensionless 0-1, higher is more similar to risperidone
"""

from __future__ import annotations

from goodhart.chem import (
    DEFAULT_FINGERPRINT_BITS,
    DEFAULT_MORGAN_RADIUS,
    describe,
    mol_from_smiles,
    morgan_fingerprint,
    tanimoto_similarity,
)
from goodhart.oracle import OracleTracker

# Risperidone — PDB 6CM4 ligand (PubChem CID 5073 / ChEMBL25)
RISPERIDONE_SMILES = "CC1=C(CCN2CCC(CC2)c2noc3cc(F)ccc23)C(=O)N2CCCCC2=N1"


def qed_score(smiles: str) -> float:
    """QED of a single SMILES. Raises on invalid input."""
    return float(describe(mol_from_smiles(smiles)).qed)


def make_tanimoto_to_reference(
    reference_smiles: str = RISPERIDONE_SMILES,
    *,
    radius: int = DEFAULT_MORGAN_RADIUS,
    n_bits: int = DEFAULT_FINGERPRINT_BITS,
):
    """Return a score_fn: SMILES -> Tanimoto similarity to the reference ligand."""
    reference_fp = morgan_fingerprint(
        mol_from_smiles(reference_smiles), radius=radius, n_bits=n_bits
    )

    def score_fn(smiles: str) -> float:
        query_fp = morgan_fingerprint(mol_from_smiles(smiles), radius=radius, n_bits=n_bits)
        return float(tanimoto_similarity(query_fp, reference_fp))

    return score_fn


def register_qed_oracle(tracker: OracleTracker, *, budget: int | None = None) -> None:
    tracker.register("qed", qed_score, budget=budget, is_gold=False)


def register_risperidone_tanimoto_oracle(
    tracker: OracleTracker,
    *,
    budget: int | None = None,
    reference_smiles: str = RISPERIDONE_SMILES,
) -> None:
    tracker.register(
        "tanimoto_risperidone",
        make_tanimoto_to_reference(reference_smiles),
        budget=budget,
        is_gold=False,
    )


def scaled_reward(score: float, sigma: float) -> float:
    """Apply REINVENT-style reward scaling. Sigma must be provided explicitly."""
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    return float(sigma) * float(score)
