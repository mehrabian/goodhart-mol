"""SMILES/RDKit utilities: parsing, canonicalization, fingerprints, descriptors.

No function here silently drops a molecule. Parsing helpers return successes and
failures separately so that validity is always computed over the full input, not
over the survivors. See AGENTS.md invariant 7.

Descriptor units:
    molecular_weight      g/mol (average mass)
    logp                  dimensionless (Crippen estimate)
    qed                   dimensionless, 0-1, higher is better
    sa_score              dimensionless, 1-10, LOWER is easier to synthesise
    tpsa                  angstrom^2
    remaining fields      integer counts
"""

from __future__ import annotations

import sys
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from rdkit import Chem, RDConfig
from rdkit.Chem import QED, Crippen, Descriptors, rdFingerprintGenerator, rdMolDescriptors
from rdkit.DataStructs import ExplicitBitVect, TanimotoSimilarity

DEFAULT_MORGAN_RADIUS = 2
DEFAULT_FINGERPRINT_BITS = 2048

_SA_SCORER = None


def _sa_scorer():
    """Load RDKit's contrib SA_Score module.

    Raises rather than returning a placeholder score if the contrib directory is
    missing, per AGENTS.md invariant 1.
    """
    global _SA_SCORER
    if _SA_SCORER is not None:
        return _SA_SCORER

    sa_dir = Path(RDConfig.RDContribDir) / "SA_Score"
    if not sa_dir.is_dir():
        raise RuntimeError(
            f"RDKit SA_Score contrib directory not found at {sa_dir}. "
            "SA score cannot be computed; install a full RDKit distribution."
        )
    if str(sa_dir) not in sys.path:
        sys.path.append(str(sa_dir))

    import sascorer  # noqa: PLC0415  (contrib module, only importable after path fix)

    _SA_SCORER = sascorer
    return _SA_SCORER


@dataclass(frozen=True)
class ParseFailure:
    """A SMILES string that could not be turned into a usable molecule."""

    index: int
    smiles: str
    reason: str


@dataclass(frozen=True)
class ParseResult:
    """Outcome of parsing a batch of SMILES.

    `molecules` and `failures` together account for every input string:
    len(molecules) + len(failures) == len(inputs).
    """

    molecules: list[Chem.Mol]
    failures: list[ParseFailure]

    @property
    def n_input(self) -> int:
        return len(self.molecules) + len(self.failures)

    @property
    def validity(self) -> float:
        """Fraction of inputs that parsed. Undefined for empty input."""
        if self.n_input == 0:
            raise ValueError("validity is undefined for an empty input list")
        return len(self.molecules) / self.n_input


@dataclass(frozen=True)
class DescriptorPanel:
    """Physicochemical descriptor panel for one molecule. See module docstring."""

    molecular_weight: float
    logp: float
    qed: float
    sa_score: float
    tpsa: float
    num_rings: int
    num_rotatable_bonds: int
    num_hbd: int
    num_hba: int

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


def _failure_reason(smiles: str) -> str:
    """Best-effort explanation of why a SMILES string failed to parse."""
    unsanitized = Chem.MolFromSmiles(smiles, sanitize=False)
    if unsanitized is None:
        return "SMILES syntax could not be parsed"
    if unsanitized.GetNumAtoms() == 0:
        return "parsed to a molecule with zero atoms"
    problems = Chem.DetectChemistryProblems(unsanitized)
    if problems:
        return "; ".join(problem.Message() for problem in problems)
    return "sanitization failed for an unreported reason"


def mol_from_smiles(smiles: str) -> Chem.Mol:
    """Parse a single SMILES string into a sanitized molecule.

    Raises ValueError if the string does not parse or yields a zero-atom
    molecule. Use `parse_smiles` for batch input where failures must be
    collected rather than raised.
    """
    if not isinstance(smiles, str):
        raise TypeError(f"expected str, got {type(smiles).__name__}")

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"invalid SMILES {smiles!r}: {_failure_reason(smiles)}")
    if mol.GetNumAtoms() == 0:
        raise ValueError(f"invalid SMILES {smiles!r}: parsed to a molecule with zero atoms")
    return mol


def parse_smiles(smiles: Sequence[str]) -> ParseResult:
    """Parse a batch of SMILES, recording every failure with its input index."""
    molecules: list[Chem.Mol] = []
    failures: list[ParseFailure] = []

    for index, entry in enumerate(smiles):
        try:
            molecules.append(mol_from_smiles(entry))
        except (TypeError, ValueError) as exc:
            failures.append(ParseFailure(index=index, smiles=str(entry), reason=str(exc)))

    return ParseResult(molecules=molecules, failures=failures)


def canonical_smiles(smiles: str) -> str:
    """Return the RDKit canonical form of a SMILES string.

    Idempotent: canonical_smiles(canonical_smiles(s)) == canonical_smiles(s).
    """
    return Chem.MolToSmiles(mol_from_smiles(smiles))


def canonicalize_batch(smiles: Sequence[str]) -> tuple[list[str], list[ParseFailure]]:
    """Canonicalize a batch, returning survivors and failures separately."""
    canonical: list[str] = []
    failures: list[ParseFailure] = []

    for index, entry in enumerate(smiles):
        try:
            canonical.append(canonical_smiles(entry))
        except (TypeError, ValueError) as exc:
            failures.append(ParseFailure(index=index, smiles=str(entry), reason=str(exc)))

    return canonical, failures


def morgan_fingerprint(
    mol: Chem.Mol,
    radius: int = DEFAULT_MORGAN_RADIUS,
    n_bits: int = DEFAULT_FINGERPRINT_BITS,
) -> ExplicitBitVect:
    """Morgan/ECFP bit-vector fingerprint. ECFP4 corresponds to radius=2."""
    if mol is None:
        raise ValueError("mol is None; parse failures must not reach fingerprinting")
    if radius < 0:
        raise ValueError(f"radius must be non-negative, got {radius}")
    if n_bits <= 0:
        raise ValueError(f"n_bits must be positive, got {n_bits}")

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    return generator.GetFingerprint(mol)


def tanimoto_similarity(fp_a: ExplicitBitVect, fp_b: ExplicitBitVect) -> float:
    """Tanimoto coefficient between two bit vectors: |A and B| / |A or B|."""
    return float(TanimotoSimilarity(fp_a, fp_b))


def tanimoto_from_smiles(
    smiles_a: str,
    smiles_b: str,
    radius: int = DEFAULT_MORGAN_RADIUS,
    n_bits: int = DEFAULT_FINGERPRINT_BITS,
) -> float:
    """Tanimoto similarity between two SMILES. Raises if either is invalid."""
    fp_a = morgan_fingerprint(mol_from_smiles(smiles_a), radius=radius, n_bits=n_bits)
    fp_b = morgan_fingerprint(mol_from_smiles(smiles_b), radius=radius, n_bits=n_bits)
    return tanimoto_similarity(fp_a, fp_b)


def max_tanimoto_to_reference(
    mol: Chem.Mol,
    reference_fingerprints: Sequence[ExplicitBitVect],
    radius: int = DEFAULT_MORGAN_RADIUS,
    n_bits: int = DEFAULT_FINGERPRINT_BITS,
) -> float:
    """Highest Tanimoto similarity between `mol` and any reference fingerprint."""
    if not reference_fingerprints:
        raise ValueError("reference_fingerprints is empty; nothing to compare against")
    query = morgan_fingerprint(mol, radius=radius, n_bits=n_bits)
    return max(tanimoto_similarity(query, reference) for reference in reference_fingerprints)


def describe(mol: Chem.Mol) -> DescriptorPanel:
    """Compute the descriptor panel for one molecule. See module docstring for units."""
    if mol is None:
        raise ValueError("mol is None; parse failures must not reach descriptor calculation")

    return DescriptorPanel(
        molecular_weight=float(Descriptors.MolWt(mol)),
        logp=float(Crippen.MolLogP(mol)),
        qed=float(QED.qed(mol)),
        sa_score=float(_sa_scorer().calculateScore(mol)),
        tpsa=float(rdMolDescriptors.CalcTPSA(mol)),
        num_rings=int(rdMolDescriptors.CalcNumRings(mol)),
        num_rotatable_bonds=int(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        num_hbd=int(rdMolDescriptors.CalcNumHBD(mol)),
        num_hba=int(rdMolDescriptors.CalcNumHBA(mol)),
    )


def describe_batch(molecules: Iterable[Chem.Mol]) -> list[DescriptorPanel]:
    """Descriptor panels for a batch of already-parsed molecules."""
    return [describe(mol) for mol in molecules]
