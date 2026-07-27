"""Generative chemistry metrics: validity, uniqueness, novelty, diversity, scaffolds.

Invalid molecules are never silently dropped. Metrics that need valid molecules
also return the failure list so callers can reconcile counts against the full
input (AGENTS.md invariant 7).

Novelty requires an explicit reference set. Calling novelty without one raises.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.DataStructs import ExplicitBitVect

from goodhart.chem import (
    DEFAULT_FINGERPRINT_BITS,
    DEFAULT_MORGAN_RADIUS,
    ParseFailure,
    canonicalize_batch,
    mol_from_smiles,
    morgan_fingerprint,
    parse_smiles,
    tanimoto_similarity,
)


@dataclass(frozen=True)
class GenerativeMetrics:
    """Summary metrics over a generated SMILES batch."""

    n_input: int
    n_valid: int
    n_invalid: int
    validity: float
    n_unique: int
    uniqueness: float
    n_novel: int | None
    novelty: float | None
    internal_diversity: float | None
    n_scaffolds: int
    n_valid_scaffolds: int

    def as_dict(self) -> dict[str, float | int | None]:
        return asdict(self)


def validity_rate(smiles: Sequence[str]) -> tuple[float, list[Chem.Mol], list[ParseFailure]]:
    """Fraction of inputs that parse. Returns survivors and failures."""
    result = parse_smiles(smiles)
    if result.n_input == 0:
        raise ValueError("validity is undefined for an empty input list")
    return result.validity, result.molecules, result.failures


def unique_canonical_smiles(smiles: Sequence[str]) -> tuple[list[str], list[ParseFailure]]:
    """Canonical unique SMILES of valid molecules, preserving first-seen order."""
    canonical, failures = canonicalize_batch(smiles)
    seen: set[str] = set()
    unique: list[str] = []
    for entry in canonical:
        if entry not in seen:
            seen.add(entry)
            unique.append(entry)
    return unique, failures


def uniqueness_rate(smiles: Sequence[str]) -> tuple[float, list[str], list[ParseFailure]]:
    """Unique canonical SMILES / valid SMILES. Undefined if no valid molecules."""
    unique, failures = unique_canonical_smiles(smiles)
    n_valid = len(smiles) - len(failures)
    if n_valid == 0:
        raise ValueError("uniqueness is undefined when no molecules are valid")
    return len(unique) / n_valid, unique, failures


def novelty_rate(
    generated_smiles: Sequence[str],
    reference_smiles: Sequence[str],
) -> tuple[float, list[str], list[ParseFailure]]:
    """Fraction of unique generated molecules absent from the reference set.

    Both generated and reference SMILES are canonicalized. Invalid generated
    molecules are excluded from the denominator and returned as failures.
    An empty reference set raises — novelty without a declared reference is
    undefined, not 1.0.
    """
    if len(reference_smiles) == 0:
        raise ValueError(
            "novelty requires a non-empty reference set; "
            "declare the ChEMBL/DRD2 snapshot before computing novelty"
        )

    reference_canonical, reference_failures = canonicalize_batch(reference_smiles)
    if len(reference_canonical) == 0:
        raise ValueError(
            f"novelty reference set produced zero valid SMILES "
            f"({len(reference_failures)} parse failures)"
        )
    reference_set = set(reference_canonical)

    unique, gen_failures = unique_canonical_smiles(generated_smiles)
    if len(unique) == 0:
        raise ValueError("novelty is undefined when no generated molecules are valid")

    novel = [s for s in unique if s not in reference_set]
    return len(novel) / len(unique), novel, gen_failures


def murcko_scaffold_smiles(mol: Chem.Mol) -> str:
    """Bemis-Murcko scaffold as a canonical SMILES string."""
    if mol is None:
        raise ValueError("mol is None; parse failures must not reach scaffold extraction")
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    if scaffold is None or scaffold.GetNumAtoms() == 0:
        raise ValueError("Murcko scaffold extraction produced an empty scaffold")
    return Chem.MolToSmiles(scaffold)


def extract_scaffolds(
    smiles: Sequence[str],
) -> tuple[list[str], list[ParseFailure], list[ParseFailure]]:
    """Murcko scaffolds for valid molecules.

    Returns (scaffolds_in_input_order_for_successes, parse_failures, scaffold_failures).
    Molecules that parse but have no extractable scaffold are scaffold_failures,
    not silently dropped.
    """
    result = parse_smiles(smiles)
    scaffolds: list[str] = []
    scaffold_failures: list[ParseFailure] = []

    # Map successes back to original indices for failure reporting.
    success_indices = [i for i in range(len(smiles)) if all(f.index != i for f in result.failures)]
    for index, mol in zip(success_indices, result.molecules, strict=True):
        try:
            scaffolds.append(murcko_scaffold_smiles(mol))
        except ValueError as exc:
            scaffold_failures.append(
                ParseFailure(index=index, smiles=str(smiles[index]), reason=str(exc))
            )

    return scaffolds, result.failures, scaffold_failures


def scaffold_count(
    smiles: Sequence[str],
) -> tuple[int, list[str], list[ParseFailure], list[ParseFailure]]:
    """Number of unique Murcko scaffolds among successfully scaffolded molecules."""
    scaffolds, parse_failures, scaffold_failures = extract_scaffolds(smiles)
    unique = sorted(set(scaffolds))
    return len(unique), unique, parse_failures, scaffold_failures


def internal_diversity(
    smiles: Sequence[str],
    radius: int = DEFAULT_MORGAN_RADIUS,
    n_bits: int = DEFAULT_FINGERPRINT_BITS,
) -> tuple[float, list[ParseFailure]]:
    """Mean pairwise Tanimoto distance (1 - similarity) over unique valid molecules.

    Requires at least two unique valid molecules. Uses Morgan fingerprints with
    the project-canonical radius/bit settings unless overridden.
    """
    unique, failures = unique_canonical_smiles(smiles)
    if len(unique) < 2:
        raise ValueError(
            f"internal diversity requires at least 2 unique valid molecules, got {len(unique)}"
        )

    fingerprints: list[ExplicitBitVect] = [
        morgan_fingerprint(mol_from_smiles(s), radius=radius, n_bits=n_bits) for s in unique
    ]

    total = 0.0
    n_pairs = 0
    for i in range(len(fingerprints)):
        for j in range(i + 1, len(fingerprints)):
            total += 1.0 - tanimoto_similarity(fingerprints[i], fingerprints[j])
            n_pairs += 1

    return total / n_pairs, failures


def compute_generative_metrics(
    generated_smiles: Sequence[str],
    reference_smiles: Sequence[str] | None = None,
    radius: int = DEFAULT_MORGAN_RADIUS,
    n_bits: int = DEFAULT_FINGERPRINT_BITS,
) -> GenerativeMetrics:
    """Compute the full generative metrics panel for a SMILES batch.

    If `reference_smiles` is None, novelty fields are set to None rather than
    fabricated. Callers that need novelty must pass an explicit reference.
    """
    if len(generated_smiles) == 0:
        raise ValueError("cannot compute generative metrics on an empty SMILES list")

    validity, _molecules, failures = validity_rate(generated_smiles)
    n_invalid = len(failures)
    n_valid = len(generated_smiles) - n_invalid

    if n_valid == 0:
        return GenerativeMetrics(
            n_input=len(generated_smiles),
            n_valid=0,
            n_invalid=n_invalid,
            validity=validity,
            n_unique=0,
            uniqueness=0.0,
            n_novel=None,
            novelty=None,
            internal_diversity=None,
            n_scaffolds=0,
            n_valid_scaffolds=0,
        )

    uniqueness, unique, _ = uniqueness_rate(generated_smiles)

    if reference_smiles is None:
        n_novel = None
        novelty = None
    else:
        novelty, novel_list, _ = novelty_rate(generated_smiles, reference_smiles)
        n_novel = len(novel_list)

    if len(unique) >= 2:
        diversity, _ = internal_diversity(generated_smiles, radius=radius, n_bits=n_bits)
    else:
        diversity = None

    n_scaffolds, _scaffold_list, _, scaffold_failures = scaffold_count(generated_smiles)
    n_valid_scaffolds = n_valid - len(scaffold_failures)

    return GenerativeMetrics(
        n_input=len(generated_smiles),
        n_valid=n_valid,
        n_invalid=n_invalid,
        validity=validity,
        n_unique=len(unique),
        uniqueness=uniqueness,
        n_novel=n_novel,
        novelty=novelty,
        internal_diversity=diversity,
        n_scaffolds=n_scaffolds,
        n_valid_scaffolds=n_valid_scaffolds,
    )
