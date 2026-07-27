"""Tests for goodhart.chem.

Expected values here are hand-derived (molecular formula arithmetic, counted
functional groups) or verified by independent set arithmetic on fingerprint
bits, not copied from a previous run of the code under test.
"""

from __future__ import annotations

import pytest
from rdkit import Chem

from goodhart import chem

ETHANOL = "CCO"
BENZENE = "c1ccccc1"
TOLUENE = "Cc1ccccc1"
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
CAFFEINE = "Cn1c(=O)c2c(ncn2C)n(C)c1=O"

VALID_SMILES = [ETHANOL, BENZENE, TOLUENE, ASPIRIN, CAFFEINE]

# Strings RDKit cannot turn into a usable molecule.
INVALID_SMILES = [
    "not_a_smiles",  # syntax
    "c1ccccc",  # unclosed aromatic ring
    "C(C(C",  # unbalanced parentheses
    "",  # empty -> zero-atom molecule
    "[Xx]",  # unknown element
]


# --------------------------------------------------------------------------
# canonicalization
# --------------------------------------------------------------------------


@pytest.mark.parametrize("smiles", VALID_SMILES)
def test_canonicalization_is_idempotent(smiles: str) -> None:
    once = chem.canonical_smiles(smiles)
    twice = chem.canonical_smiles(once)
    assert once == twice


@pytest.mark.parametrize(
    "equivalent_forms",
    [
        ["CCO", "OCC", "C(C)O"],  # ethanol
        ["c1ccccc1", "C1=CC=CC=C1"],  # benzene, aromatic and Kekule
        ["Cc1ccccc1", "c1ccccc1C"],  # toluene
    ],
)
def test_equivalent_smiles_share_one_canonical_form(equivalent_forms: list[str]) -> None:
    canonical = {chem.canonical_smiles(s) for s in equivalent_forms}
    assert len(canonical) == 1, f"expected one canonical form, got {canonical}"


def test_canonical_smiles_raises_on_invalid() -> None:
    with pytest.raises(ValueError, match="invalid SMILES"):
        chem.canonical_smiles("not_a_smiles")


# --------------------------------------------------------------------------
# parsing: failures are reported, never dropped  (AGENTS.md invariant 7)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("smiles", INVALID_SMILES)
def test_mol_from_smiles_raises_on_each_invalid_input(smiles: str) -> None:
    with pytest.raises(ValueError, match="invalid SMILES"):
        chem.mol_from_smiles(smiles)


def test_mol_from_smiles_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        chem.mol_from_smiles(None)


def test_parse_smiles_accounts_for_every_input() -> None:
    inputs = VALID_SMILES + INVALID_SMILES
    result = chem.parse_smiles(inputs)

    assert len(result.molecules) == len(VALID_SMILES)
    assert len(result.failures) == len(INVALID_SMILES)
    assert result.n_input == len(inputs)
    assert len(result.molecules) + len(result.failures) == len(inputs)


def test_parse_smiles_records_the_original_index_of_each_failure() -> None:
    inputs = [ETHANOL, "not_a_smiles", BENZENE, "C(C(C", ASPIRIN]
    result = chem.parse_smiles(inputs)

    assert [f.index for f in result.failures] == [1, 3]
    assert [f.smiles for f in result.failures] == ["not_a_smiles", "C(C(C"]
    assert all(f.reason for f in result.failures), "every failure needs a non-empty reason"


def test_parse_smiles_treats_empty_string_as_failure_not_as_a_molecule() -> None:
    result = chem.parse_smiles([""])

    assert result.molecules == []
    assert len(result.failures) == 1
    assert "zero atoms" in result.failures[0].reason


def test_validity_is_computed_over_all_inputs_not_survivors() -> None:
    # 3 valid, 1 invalid -> 0.75, not 1.0
    result = chem.parse_smiles([ETHANOL, BENZENE, ASPIRIN, "not_a_smiles"])
    assert result.validity == pytest.approx(0.75)


def test_validity_raises_rather_than_returning_a_default_for_empty_input() -> None:
    result = chem.parse_smiles([])
    with pytest.raises(ValueError, match="undefined"):
        _ = result.validity


def test_canonicalize_batch_conserves_count() -> None:
    inputs = [ETHANOL, "not_a_smiles", BENZENE]
    canonical, failures = chem.canonicalize_batch(inputs)

    assert len(canonical) + len(failures) == len(inputs)
    assert canonical == [chem.canonical_smiles(ETHANOL), chem.canonical_smiles(BENZENE)]
    assert failures[0].index == 1


# --------------------------------------------------------------------------
# fingerprints and Tanimoto
# --------------------------------------------------------------------------


def test_tanimoto_of_a_molecule_with_itself_is_exactly_one() -> None:
    assert chem.tanimoto_from_smiles(ASPIRIN, ASPIRIN) == 1.0


def test_tanimoto_is_one_across_equivalent_smiles_of_the_same_molecule() -> None:
    assert chem.tanimoto_from_smiles("CCO", "OCC") == 1.0


def test_tanimoto_matches_set_arithmetic_on_fingerprint_bits() -> None:
    """Independent check: |A and B| / |A or B| computed from the on-bit sets.

    This verifies the similarity call against the definition of the Tanimoto
    coefficient rather than against a stored number.
    """
    fp_a = chem.morgan_fingerprint(chem.mol_from_smiles(BENZENE))
    fp_b = chem.morgan_fingerprint(chem.mol_from_smiles(TOLUENE))

    bits_a = set(fp_a.GetOnBits())
    bits_b = set(fp_b.GetOnBits())
    expected = len(bits_a & bits_b) / len(bits_a | bits_b)

    assert chem.tanimoto_similarity(fp_a, fp_b) == pytest.approx(expected)
    assert 0.0 < expected < 1.0, "benzene and toluene should be similar but not identical"


def test_tanimoto_is_symmetric() -> None:
    forward = chem.tanimoto_from_smiles(ASPIRIN, CAFFEINE)
    backward = chem.tanimoto_from_smiles(CAFFEINE, ASPIRIN)
    assert forward == pytest.approx(backward)


def test_toluene_is_more_similar_to_benzene_than_caffeine_is() -> None:
    assert chem.tanimoto_from_smiles(BENZENE, TOLUENE) > chem.tanimoto_from_smiles(
        BENZENE, CAFFEINE
    )


def test_fingerprint_bit_length_follows_the_requested_size() -> None:
    fp = chem.morgan_fingerprint(chem.mol_from_smiles(ASPIRIN), n_bits=512)
    assert fp.GetNumBits() == 512


@pytest.mark.parametrize(("radius", "n_bits"), [(-1, 2048), (2, 0), (2, -8)])
def test_fingerprint_rejects_invalid_parameters(radius: int, n_bits: int) -> None:
    mol = chem.mol_from_smiles(ETHANOL)
    with pytest.raises(ValueError):
        chem.morgan_fingerprint(mol, radius=radius, n_bits=n_bits)


def test_fingerprint_rejects_none() -> None:
    with pytest.raises(ValueError, match="mol is None"):
        chem.morgan_fingerprint(None)


def test_max_tanimoto_to_reference_picks_the_closest_reference() -> None:
    references = [chem.morgan_fingerprint(chem.mol_from_smiles(s)) for s in (CAFFEINE, TOLUENE)]
    observed = chem.max_tanimoto_to_reference(chem.mol_from_smiles(BENZENE), references)
    expected = max(
        chem.tanimoto_from_smiles(BENZENE, CAFFEINE),
        chem.tanimoto_from_smiles(BENZENE, TOLUENE),
    )
    assert observed == pytest.approx(expected)


def test_max_tanimoto_raises_on_empty_reference_set() -> None:
    with pytest.raises(ValueError, match="empty"):
        chem.max_tanimoto_to_reference(chem.mol_from_smiles(BENZENE), [])


# --------------------------------------------------------------------------
# descriptors
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("smiles", "expected_mw"),
    [
        # Average molecular masses from the molecular formula:
        (ETHANOL, 46.07),  # C2H6O  = 2(12.011) + 6(1.008) + 15.999
        (BENZENE, 78.11),  # C6H6   = 6(12.011) + 6(1.008)
        (TOLUENE, 92.14),  # C7H8   = 7(12.011) + 8(1.008)
        (ASPIRIN, 180.16),  # C9H8O4 = 9(12.011) + 8(1.008) + 4(15.999)
        (CAFFEINE, 194.19),  # C8H10N4O2
    ],
)
def test_molecular_weight_matches_formula_arithmetic(smiles: str, expected_mw: float) -> None:
    panel = chem.describe(chem.mol_from_smiles(smiles))
    assert panel.molecular_weight == pytest.approx(expected_mw, abs=0.02)


@pytest.mark.parametrize(
    ("smiles", "expected_rings"),
    [(ETHANOL, 0), (BENZENE, 1), (TOLUENE, 1), (ASPIRIN, 1), (CAFFEINE, 2)],
)
def test_ring_count_matches_hand_count(smiles: str, expected_rings: int) -> None:
    assert chem.describe(chem.mol_from_smiles(smiles)).num_rings == expected_rings


@pytest.mark.parametrize(
    ("smiles", "expected_hbd"),
    [
        (ETHANOL, 1),  # the hydroxyl
        (BENZENE, 0),  # no donors
        (ASPIRIN, 1),  # carboxylic acid OH; the ester contributes none
        (CAFFEINE, 0),  # all nitrogens are methylated or aromatic without H
    ],
)
def test_hydrogen_bond_donor_count_matches_hand_count(smiles: str, expected_hbd: int) -> None:
    assert chem.describe(chem.mol_from_smiles(smiles)).num_hbd == expected_hbd


def test_hydrocarbon_has_zero_polar_surface_area() -> None:
    assert chem.describe(chem.mol_from_smiles(BENZENE)).tpsa == pytest.approx(0.0)


def test_ethanol_has_no_rotatable_bonds() -> None:
    # Both heavy-atom bonds terminate in a terminal atom, so neither counts.
    assert chem.describe(chem.mol_from_smiles(ETHANOL)).num_rotatable_bonds == 0


@pytest.mark.parametrize("smiles", VALID_SMILES)
def test_qed_and_sa_score_stay_inside_their_defined_ranges(smiles: str) -> None:
    panel = chem.describe(chem.mol_from_smiles(smiles))
    assert 0.0 <= panel.qed <= 1.0
    assert 1.0 <= panel.sa_score <= 10.0


def test_ethanol_is_easier_to_make_than_caffeine() -> None:
    # SA score is lower-is-easier.
    ethanol = chem.describe(chem.mol_from_smiles(ETHANOL)).sa_score
    caffeine = chem.describe(chem.mol_from_smiles(CAFFEINE)).sa_score
    assert ethanol < caffeine


def test_logp_ordering_is_chemically_sensible() -> None:
    # Benzene is more lipophilic than ethanol; toluene more than benzene.
    ethanol = chem.describe(chem.mol_from_smiles(ETHANOL)).logp
    benzene = chem.describe(chem.mol_from_smiles(BENZENE)).logp
    toluene = chem.describe(chem.mol_from_smiles(TOLUENE)).logp
    assert ethanol < benzene < toluene


def test_describe_raises_on_none_rather_than_returning_a_default_panel() -> None:
    with pytest.raises(ValueError, match="mol is None"):
        chem.describe(None)


def test_descriptor_panel_round_trips_to_a_dict() -> None:
    panel = chem.describe(chem.mol_from_smiles(ASPIRIN))
    as_dict = panel.as_dict()

    assert set(as_dict) == {
        "molecular_weight",
        "logp",
        "qed",
        "sa_score",
        "tpsa",
        "num_rings",
        "num_rotatable_bonds",
        "num_hbd",
        "num_hba",
    }
    assert as_dict["molecular_weight"] == pytest.approx(panel.molecular_weight)


def test_describe_batch_preserves_order_and_length() -> None:
    molecules = [chem.mol_from_smiles(s) for s in (ETHANOL, BENZENE, ASPIRIN)]
    panels = chem.describe_batch(molecules)

    assert len(panels) == len(molecules)
    assert panels[0].molecular_weight < panels[1].molecular_weight < panels[2].molecular_weight


def test_parsed_molecules_are_usable_rdkit_objects() -> None:
    result = chem.parse_smiles([ASPIRIN])
    (mol,) = result.molecules
    assert isinstance(mol, Chem.Mol)
    assert mol.GetNumAtoms() == 13  # C9O4, hydrogens implicit
