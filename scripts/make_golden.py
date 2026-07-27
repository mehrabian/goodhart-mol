#!/usr/bin/env python3
"""Generate the descriptor golden file under the CURRENT pinned environment.

Deliberately a generator rather than hardcoded values: nobody — human or agent —
should type descriptor numbers they did not compute. Run once after pinning the
environment, sanity-check the output by eye, then commit it.

    python scripts/make_golden.py            # writes tests/golden_descriptors.json
    python scripts/make_golden.py --show     # print, don't write

The committed file is a CHARACTERIZATION baseline. It does not prove the values
are chemically correct; it detects whether they CHANGE. Correctness is covered
separately by the invariant and externally-anchored tests in
tests/test_descriptors.py.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from rdkit import Chem, RDConfig, rdBase
from rdkit.Chem import QED, Descriptors

sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
try:
    import sascorer  # type: ignore

    HAVE_SA = True
except Exception:  # pragma: no cover
    HAVE_SA = False

OUT = Path("tests/golden_descriptors.json")

# Small, chemically diverse, all hand-identifiable. Keep this set STABLE —
# changing the molecules invalidates the baseline.
PROBES: dict[str, str] = {
    "ethanol": "CCO",
    "benzene": "c1ccccc1",
    "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "salicylic_acid": "Oc1ccccc1C(=O)O",
    "ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "paracetamol": "CC(=O)Nc1ccc(O)cc1",
    "naphthalene": "c1ccc2ccccc2c1",
}


def descriptors(smiles: str) -> dict[str, float | int]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse: {smiles!r}")
    row: dict[str, float | int] = {
        "canonical_smiles": Chem.MolToSmiles(mol),
        "mol_wt": round(Descriptors.MolWt(mol), 6),
        "exact_mol_wt": round(Descriptors.ExactMolWt(mol), 6),
        "mol_logp": round(Descriptors.MolLogP(mol), 6),
        "tpsa": round(Descriptors.TPSA(mol), 6),
        "qed": round(QED.qed(mol), 8),
        "num_hbd": Descriptors.NumHDonors(mol),
        "num_hba": Descriptors.NumHAcceptors(mol),
        "num_rings": Descriptors.RingCount(mol),
        "num_rotatable_bonds": Descriptors.NumRotatableBonds(mol),
        "heavy_atom_count": mol.GetNumHeavyAtoms(),
    }
    if HAVE_SA:
        row["sa_score"] = round(sascorer.calculateScore(mol), 8)
    return row


def build() -> dict:
    return {
        "_meta": {
            "rdkit_version": rdBase.rdkitVersion,
            "sa_score_available": HAVE_SA,
            "note": (
                "Characterization baseline. Detects change, not correctness. "
                "Regenerate ONLY alongside a deliberate, logged environment change."
            ),
        },
        "molecules": {name: descriptors(smi) for name, smi in PROBES.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true", help="print instead of writing")
    args = ap.parse_args()

    data = build()
    text = json.dumps(data, indent=2, sort_keys=True)

    if args.show:
        print(text)
        return

    if OUT.exists():
        existing = json.loads(OUT.read_text())
        old_v = existing.get("_meta", {}).get("rdkit_version")
        new_v = data["_meta"]["rdkit_version"]
        print(f"Golden file exists (rdkit {old_v}); current env is rdkit {new_v}.")
        print("Overwriting a baseline invalidates comparison to prior runs.")
        if input("Type OVERWRITE to proceed: ").strip() != "OVERWRITE":
            print("aborted.")
            return

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text)
    print(f"wrote {OUT} under rdkit {data['_meta']['rdkit_version']}")
    print("Sanity-check a few values by eye, then commit.")


if __name__ == "__main__":
    main()
