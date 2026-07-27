"""Descriptor and fingerprint tests, in four layers with different jobs.

The distinction matters, because "don't assert against your own output" is right
for one layer and wrong for another:

  1. INVARIANTS          — properties true by definition, no external data needed.
  2. EXTERNAL ANCHORS    — values derivable from outside the code (periodic table,
                           molecular formula, published key definitions).
  3. ORDERING            — chemical facts stated as inequalities. Robust to
                           version drift and to fingerprint parameter choices.
  4. CHARACTERIZATION    — snapshot vs. a golden file generated under the pinned
                           environment. Its purpose is DRIFT DETECTION, not
                           correctness, so comparing against previously-computed
                           output is exactly the right thing here.

Layer 4 is not circular the way a fabricated correctness assertion would be: it
never claims a value is right, only that it has not silently changed.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import Descriptors, rdFingerprintGenerator

GOLDEN = Path(__file__).parent / "golden_descriptors.json"

# Canonical fingerprint settings for the whole project. Changing these changes
# every similarity number, so they live in one place and are asserted below.
FP_RADIUS = 2
FP_SIZE = 2048


def fp(mol):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_SIZE)
    return gen.GetFingerprint(mol)


def m(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, f"failed to parse {smiles!r}"
    return mol


ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
SALICYLIC = "Oc1ccccc1C(=O)O"
CAFFEINE = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
ETHANOL = "CCO"
BENZENE = "c1ccccc1"


# ---------------------------------------------------------------------------
# Layer 1: invariants
# ---------------------------------------------------------------------------


def test_tanimoto_self_similarity_is_one():
    f = fp(m(ASPIRIN))
    assert DataStructs.TanimotoSimilarity(f, f) == 1.0


def test_tanimoto_is_symmetric():
    a, b = fp(m(ASPIRIN)), fp(m(CAFFEINE))
    assert DataStructs.TanimotoSimilarity(a, b) == DataStructs.TanimotoSimilarity(b, a)


def test_tanimoto_is_bounded():
    pairs = [(ASPIRIN, SALICYLIC), (ASPIRIN, CAFFEINE), (ETHANOL, BENZENE)]
    for x, y in pairs:
        s = DataStructs.TanimotoSimilarity(fp(m(x)), fp(m(y)))
        assert 0.0 <= s <= 1.0


def test_tanimoto_matches_set_definition():
    """RDKit's metric == |A∩B|/|A∪B| over on-bits.

    Validates the METRIC. Note it does NOT validate the fingerprint: both sides
    consume the same bits, so a wrong featurization passes. That gap is covered
    by the external-anchor and ordering layers below.
    """
    for x, y in [(ASPIRIN, SALICYLIC), (ASPIRIN, CAFFEINE), (ETHANOL, BENZENE)]:
        fa, fb = fp(m(x)), fp(m(y))
        A, B = set(fa.GetOnBits()), set(fb.GetOnBits())
        expected = len(A & B) / len(A | B)
        assert DataStructs.TanimotoSimilarity(fa, fb) == pytest.approx(expected, abs=1e-12)


def test_canonicalization_is_idempotent():
    for smi in [ASPIRIN, CAFFEINE, SALICYLIC, ETHANOL, BENZENE]:
        once = Chem.MolToSmiles(m(smi))
        twice = Chem.MolToSmiles(m(once))
        assert once == twice


def test_equivalent_smiles_canonicalize_identically():
    """Same molecule, different input strings -> same canonical form."""
    assert Chem.MolToSmiles(m("OCC")) == Chem.MolToSmiles(m("CCO"))
    assert Chem.MolToSmiles(m("C1=CC=CC=C1")) == Chem.MolToSmiles(m("c1ccccc1"))


# ---------------------------------------------------------------------------
# Layer 2: external anchors (ground truth from outside the code)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "smiles,formula_mw,name",
    [
        (ETHANOL, 2 * 12.011 + 6 * 1.008 + 1 * 15.999, "ethanol C2H6O"),
        (BENZENE, 6 * 12.011 + 6 * 1.008, "benzene C6H6"),
        (ASPIRIN, 9 * 12.011 + 8 * 1.008 + 4 * 15.999, "aspirin C9H8O4"),
        (CAFFEINE, 8 * 12.011 + 10 * 1.008 + 4 * 14.007 + 2 * 15.999, "caffeine C8H10N4O2"),
    ],
)
def test_molwt_matches_formula_from_atomic_weights(smiles, formula_mw, name):
    """MW derived from the periodic table, independent of RDKit."""
    assert Descriptors.MolWt(m(smiles)) == pytest.approx(formula_mw, abs=0.01), name


def test_molwt_and_exactmolwt_are_not_interchangeable():
    """Guard against the classic mixup.

    Average MW and monoisotopic mass differ by ~0.12 Da for aspirin. A loose
    tolerance would let a MolWt/ExactMolWt swap pass silently, so assert the
    two are distinct and each near its own expected value.
    """
    mol = m(ASPIRIN)
    avg, exact = Descriptors.MolWt(mol), Descriptors.ExactMolWt(mol)
    assert avg == pytest.approx(180.159, abs=0.01)
    assert exact == pytest.approx(180.042, abs=0.01)
    assert abs(avg - exact) > 0.05


@pytest.mark.parametrize(
    "smiles,expected,name",
    [
        (BENZENE, 1, "benzene: one ring"),
        ("c1ccc2ccccc2c1", 2, "naphthalene: two rings"),
        (ASPIRIN, 1, "aspirin: one ring"),
        (CAFFEINE, 2, "caffeine: fused bicyclic"),
        (ETHANOL, 0, "ethanol: acyclic"),
    ],
)
def test_ring_count_by_inspection(smiles, expected, name):
    assert Descriptors.RingCount(m(smiles)) == expected, name


@pytest.mark.parametrize(
    "smiles,expected,name",
    [
        (ETHANOL, 1, "ethanol: one OH"),
        (BENZENE, 0, "benzene: no donors"),
        (SALICYLIC, 2, "salicylic acid: phenol OH + carboxylic OH"),
        (CAFFEINE, 0, "caffeine: no N-H or O-H"),
    ],
)
def test_hbd_count_by_inspection(smiles, expected, name):
    assert Descriptors.NumHDonors(m(smiles)) == expected, name


def test_heavy_atom_count_by_counting():
    assert m(ETHANOL).GetNumHeavyAtoms() == 3  # C, C, O
    assert m(BENZENE).GetNumHeavyAtoms() == 6
    assert m(ASPIRIN).GetNumHeavyAtoms() == 13  # C9 + O4


# ---------------------------------------------------------------------------
# Layer 3: ordering (chemical knowledge as inequalities — drift-robust)
# ---------------------------------------------------------------------------


def test_similarity_ordering_reflects_chemistry():
    """Aspirin resembles salicylic acid (its parent) far more than caffeine.

    This is the test that actually catches a broken fingerprint: it depends on
    the featurization being meaningful, and it survives version drift because
    it asserts a relationship rather than a value.
    """
    a = fp(m(ASPIRIN))
    close = DataStructs.TanimotoSimilarity(a, fp(m(SALICYLIC)))
    far = DataStructs.TanimotoSimilarity(a, fp(m(CAFFEINE)))
    assert close > far, f"expected aspirin~salicylic ({close:.3f}) > aspirin~caffeine ({far:.3f})"
    assert close > 0.3, f"parent/derivative pair should be clearly similar, got {close:.3f}"
    assert far < 0.25, f"unrelated pair should be clearly dissimilar, got {far:.3f}"


def test_logp_ordering_reflects_polarity():
    """Benzene is lipophilic; ethanol is not. Caffeine is polar."""
    logp = {
        n: Descriptors.MolLogP(m(s))
        for n, s in [("benzene", BENZENE), ("ethanol", ETHANOL), ("caffeine", CAFFEINE)]
    }
    assert logp["benzene"] > logp["ethanol"]
    assert logp["caffeine"] < logp["benzene"]


def test_fingerprint_settings_are_the_project_canon():
    """Pin the featurization explicitly. Silent changes here invalidate every
    similarity and diversity number in the project."""
    assert (FP_RADIUS, FP_SIZE) == (2, 2048)
    assert fp(m(ASPIRIN)).GetNumBits() == FP_SIZE


# ---------------------------------------------------------------------------
# Layer 4: characterization / drift detection
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not GOLDEN.exists(), reason="run scripts/make_golden.py once after pinning the env"
)
def test_descriptors_have_not_drifted():
    """Compare every descriptor to the golden snapshot.

    Failure here does not mean the code is wrong — it means the environment
    changed and previously computed numbers are no longer comparable. Resolve by
    restoring the pinned env, or by deliberately regenerating the baseline AND
    re-running every comparison arm AND logging it in docs/DECISIONS.md.
    """
    golden = json.loads(GOLDEN.read_text())
    recorded_version = golden["_meta"]["rdkit_version"]

    mismatches: list[str] = []
    for name, expected in golden["molecules"].items():
        mol = Chem.MolFromSmiles(expected["canonical_smiles"])
        assert mol is not None, f"golden entry {name} no longer parses"

        actual = {
            "mol_wt": Descriptors.MolWt(mol),
            "exact_mol_wt": Descriptors.ExactMolWt(mol),
            "mol_logp": Descriptors.MolLogP(mol),
            "tpsa": Descriptors.TPSA(mol),
            "num_hbd": Descriptors.NumHDonors(mol),
            "num_hba": Descriptors.NumHAcceptors(mol),
            "num_rings": Descriptors.RingCount(mol),
            "num_rotatable_bonds": Descriptors.NumRotatableBonds(mol),
            "heavy_atom_count": mol.GetNumHeavyAtoms(),
        }
        for key, got in actual.items():
            want = expected[key]
            ok = (got == want) if isinstance(want, int) else math.isclose(got, want, abs_tol=1e-4)
            if not ok:
                mismatches.append(f"  {name}.{key}: golden={want} current={got}")

    assert not mismatches, (
        f"Descriptor drift detected.\nGolden file was generated under rdkit "
        f"{recorded_version}; this environment is rdkit {rdBase.rdkitVersion}.\n"
        + "\n".join(mismatches)
        + "\n\nPrior numbers are not comparable to new ones until this is resolved."
    )


@pytest.mark.skipif(not GOLDEN.exists(), reason="no golden file yet")
def test_golden_file_matches_current_rdkit_version():
    """Loud early warning: the golden file was built on a different RDKit."""
    golden = json.loads(GOLDEN.read_text())
    recorded = golden["_meta"]["rdkit_version"]
    assert recorded == rdBase.rdkitVersion, (
        f"Golden baseline built under rdkit {recorded}, running rdkit "
        f"{rdBase.rdkitVersion}. Pin the environment or deliberately rebaseline."
    )
