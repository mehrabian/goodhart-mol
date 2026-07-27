#!/usr/bin/env python3
"""Build a property-matched decoy set for the DRD2 gold oracle (Stage 4).

Why property matching rather than random decoys
----------------------------------------------
A classifier trained on DRD2 actives vs. *randomly chosen* molecules learns the
property distribution of the active set — most cheaply, molecular weight — rather
than pharmacology. That is the well-known DUD-E bias. Such a gold oracle becomes a
size detector, and a Stage 4 "proxy diverges from gold" result computed against it
would be an artefact of the decoy choice.

Mitigation implemented here: every decoy is matched to a specific active on six
physicochemical properties (the DUD-E panel), so the two classes are
distributionally similar in those properties and the classifier is forced onto
structural/topological signal instead.

Two negative sources are produced
---------------------------------
1. `measured_inactive` — molecules with a measured DRD2 pChEMBL <= --pchembl-max.
   Ground truth, but thin (a few hundred).
2. `property_matched_decoy` — molecules with no recorded DRD2 activity at all,
   matched to an active on the property panel. Presumed inactive, which is the
   standard assumption and is recorded as such in the metadata.

Matching properties (all computed locally with RDKit, never taken from the API so
they are consistent with the rest of the project):
    molecular weight, cLogP, rotatable bonds, HBD, HBA, net formal charge

Nothing here silently drops or substitutes a molecule. Molecules that fail to
parse are counted and reported; actives that cannot be matched to enough decoys
are reported as a shortfall rather than being quietly filled with random picks.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

CHEMBL_ACTIVITY_URL = "https://www.ebi.ac.uk/chembl/api/data/activity.json"
CHEMBL_MOLECULE_URL = "https://www.ebi.ac.uk/chembl/api/data/molecule.json"

DEFAULT_TARGET_CHEMBL_ID = "CHEMBL217"
DEFAULT_PCHEMBL_MAX = 5.0
DEFAULT_DECOY_RATIO = 5
DEFAULT_POOL_SIZE = 60000
DEFAULT_POOL_BINS = 20
DEFAULT_SEED = 42

# DUD-E style matching tolerances. Deliberately explicit rather than tuned:
# tight enough that the classes overlap in these properties, loose enough that a
# match can be found for most actives from a pool of this size.
TOLERANCES = {
    "mw": 25.0,  # g/mol
    "logp": 1.0,  # dimensionless (Crippen)
    "rotb": 1,  # count
    "hbd": 1,  # count
    "hba": 2,  # count
    "charge": 0,  # net formal charge must match exactly
}

# Property scales used to normalise the distance when several candidates fit
# inside the tolerance box. Same units as TOLERANCES.
_DISTANCE_SCALE = np.array([25.0, 1.0, 1.0, 1.0, 2.0], dtype=float)

PROPERTY_FIELDS = ("mw", "logp", "rotb", "hbd", "hba", "charge")


@dataclass(frozen=True)
class Compound:
    smiles: str
    chembl_id: str
    mw: float
    logp: float
    rotb: int
    hbd: int
    hba: int
    charge: int

    def vector(self) -> np.ndarray:
        """Continuous/count properties used for nearest-neighbour tie-breaking."""
        return np.array([self.mw, self.logp, self.rotb, self.hbd, self.hba], dtype=float)


def compute_properties(smiles: str, chembl_id: str) -> Compound:
    """Compute the matching panel for one SMILES. Raises if it does not parse."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse {smiles!r} ({chembl_id})")
    return Compound(
        smiles=Chem.MolToSmiles(mol),
        chembl_id=chembl_id,
        mw=float(Descriptors.MolWt(mol)),
        logp=float(Crippen.MolLogP(mol)),
        rotb=int(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        hbd=int(rdMolDescriptors.CalcNumHBD(mol)),
        hba=int(rdMolDescriptors.CalcNumHBA(mol)),
        charge=int(Chem.GetFormalCharge(mol)),
    )


def build_compounds(
    rows: list[dict[str, str]], *, label: str
) -> tuple[list[Compound], list[tuple[str, str]]]:
    """Compute properties for a batch, returning survivors and failures separately.

    Follows AGENTS.md invariant 7: failures are returned, never dropped.
    """
    compounds: list[Compound] = []
    failures: list[tuple[str, str]] = []
    for row in rows:
        try:
            compounds.append(compute_properties(row["smiles"], row["molecule_chembl_id"]))
        except ValueError as exc:
            failures.append((row["molecule_chembl_id"], str(exc)))
    print(
        f"  [{label}] {len(compounds)} parsed, {len(failures)} failed to parse",
        file=sys.stderr,
    )
    return compounds, failures


def _get_json(url: str, *, timeout: int = 180) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def fetch_drd2_activities(
    *,
    target_chembl_id: str,
    pchembl_max: float | None = None,
    pchembl_min: float | None = None,
    max_records: int,
) -> list[dict[str, str]]:
    """Fetch DRD2 activity records, optionally bounded by pChEMBL.

    With neither bound set this returns every DRD2-annotated molecule, which is
    what the decoy exclusion list needs.
    """
    rows: list[dict[str, str]] = []
    page_size = min(1000, max_records)
    offset = 0

    while len(rows) < max_records:
        params: dict[str, str] = {
            "target_chembl_id": target_chembl_id,
            "limit": str(page_size),
            "offset": str(offset),
            "only": "canonical_smiles,molecule_chembl_id,pchembl_value,assay_chembl_id",
        }
        if pchembl_max is not None:
            params["pchembl_value__lte"] = str(pchembl_max)
        if pchembl_min is not None:
            params["pchembl_value__gte"] = str(pchembl_min)

        payload = _get_json(f"{CHEMBL_ACTIVITY_URL}?{urllib.parse.urlencode(params)}")
        activities = payload.get("activities") or []
        if not activities:
            break

        for activity in activities:
            smiles = activity.get("canonical_smiles")
            chembl_id = activity.get("molecule_chembl_id")
            if not smiles or not chembl_id:
                continue
            rows.append(
                {
                    "smiles": smiles,
                    "molecule_chembl_id": chembl_id,
                    "pchembl_value": (
                        str(activity["pchembl_value"])
                        if activity.get("pchembl_value") is not None
                        else ""
                    ),
                    "assay_chembl_id": activity.get("assay_chembl_id") or "",
                }
            )
            if len(rows) >= max_records:
                break

        offset += page_size
        print(f"  fetched {len(rows)} activity records", file=sys.stderr)
        if not (payload.get("page_meta") or {}).get("next"):
            break

    return rows


def _fetch_pool_slice(
    *,
    mw_min: float,
    mw_max: float,
    want: int,
) -> list[dict[str, str]]:
    """Fetch up to `want` small molecules with MW inside a single bin."""
    rows: list[dict[str, str]] = []
    page_size = min(1000, want)
    offset = 0

    while len(rows) < want:
        params = {
            "molecule_properties__full_mwt__gte": f"{mw_min:.1f}",
            "molecule_properties__full_mwt__lte": f"{mw_max:.1f}",
            "molecule_type": "Small molecule",
            "limit": str(page_size),
            "offset": str(offset),
            "only": "molecule_chembl_id,molecule_structures",
        }
        payload = _get_json(f"{CHEMBL_MOLECULE_URL}?{urllib.parse.urlencode(params)}")
        molecules = payload.get("molecules") or []
        if not molecules:
            break

        for molecule in molecules:
            structures = molecule.get("molecule_structures") or {}
            smiles = structures.get("canonical_smiles")
            chembl_id = molecule.get("molecule_chembl_id")
            if not smiles or not chembl_id:
                continue
            rows.append({"smiles": smiles, "molecule_chembl_id": chembl_id})
            if len(rows) >= want:
                break

        offset += page_size
        if not (payload.get("page_meta") or {}).get("next"):
            break

    return rows


def fetch_decoy_pool(
    *,
    pool_size: int,
    active_mw: list[float],
    n_bins: int,
) -> list[dict[str, str]]:
    """Fetch a decoy pool stratified over the actives' MW distribution.

    A flat query across the whole MW envelope wastes most of the pool on ranges
    where few actives live, which is what starves the matcher. Instead the pool
    budget is allocated across MW bins in proportion to how many actives fall in
    each bin, so candidate density tracks demand.

    All matching properties are still recomputed locally with RDKit; the API MW
    filter only selects which molecules to download.
    """
    if pool_size <= 0:
        raise ValueError(f"pool_size must be positive, got {pool_size}")
    if n_bins <= 0:
        raise ValueError(f"n_bins must be positive, got {n_bins}")

    counts, edges = np.histogram(active_mw, bins=n_bins)
    total = int(counts.sum())
    if total == 0:
        raise ValueError("actives have no MW values; cannot stratify the pool")

    rows: list[dict[str, str]] = []
    seen_ids: set[str] = set()

    for index, count in enumerate(counts):
        if count == 0:
            continue
        # Widen each bin by the MW tolerance so a match exists for actives
        # sitting at a bin edge.
        lo = float(edges[index]) - TOLERANCES["mw"]
        hi = float(edges[index + 1]) + TOLERANCES["mw"]
        want = max(1, round(pool_size * count / total))

        got = _fetch_pool_slice(mw_min=lo, mw_max=hi, want=want)
        fresh = [r for r in got if r["molecule_chembl_id"] not in seen_ids]
        seen_ids.update(r["molecule_chembl_id"] for r in fresh)
        rows.extend(fresh)
        print(
            f"  MW bin [{lo:7.1f}, {hi:7.1f}]: {count:5d} actives -> "
            f"requested {want:6d}, kept {len(fresh):6d} (pool now {len(rows)})",
            file=sys.stderr,
        )

    if not rows:
        raise RuntimeError("ChEMBL molecule queries returned zero pool candidates")
    return rows


def _tolerance_key(compound: Compound) -> tuple[int, int, int, int, int, int]:
    """Bucket a compound so candidates inside the tolerance box are found in O(1).

    Each continuous property is floored onto a grid of its tolerance width. A
    match must lie within +/- one tolerance, so it is in this bucket or one of
    the neighbouring buckets; `_candidate_keys` enumerates those.
    """
    return (
        int(compound.mw // TOLERANCES["mw"]),
        int(compound.logp // TOLERANCES["logp"]),
        int(compound.rotb // max(TOLERANCES["rotb"], 1)),
        compound.hbd,
        compound.hba,
        compound.charge,
    )


def _candidate_keys(compound: Compound):
    """Neighbouring buckets that can contain a within-tolerance match."""
    base = _tolerance_key(compound)
    hbd_tol = int(TOLERANCES["hbd"])
    hba_tol = int(TOLERANCES["hba"])
    for d_mw in (-1, 0, 1):
        for d_logp in (-1, 0, 1):
            for d_rotb in (-1, 0, 1):
                for d_hbd in range(-hbd_tol, hbd_tol + 1):
                    for d_hba in range(-hba_tol, hba_tol + 1):
                        yield (
                            base[0] + d_mw,
                            base[1] + d_logp,
                            base[2] + d_rotb,
                            base[3] + d_hbd,
                            base[4] + d_hba,
                            base[5],
                        )


def _within_tolerance(active: Compound, candidate: Compound) -> bool:
    return (
        abs(active.mw - candidate.mw) <= TOLERANCES["mw"]
        and abs(active.logp - candidate.logp) <= TOLERANCES["logp"]
        and abs(active.rotb - candidate.rotb) <= TOLERANCES["rotb"]
        and abs(active.hbd - candidate.hbd) <= TOLERANCES["hbd"]
        and abs(active.hba - candidate.hba) <= TOLERANCES["hba"]
        and active.charge == candidate.charge
    )


def match_decoys(
    actives: list[Compound],
    pool: list[Compound],
    *,
    ratio: int,
    seed: int,
) -> tuple[dict[str, list[Compound]], dict[str, int]]:
    """Assign `ratio` property-matched decoys to each active, without replacement.

    Deterministic given (actives order, pool order, ratio, seed). Actives are
    processed in ascending order of how many candidates they have available, so
    the hardest-to-match actives get first claim on the scarce candidates.

    Returns (assignments, shortfalls). A shortfall is an active that could not be
    given `ratio` decoys; these are reported, never silently padded.
    """
    if ratio <= 0:
        raise ValueError(f"ratio must be positive, got {ratio}")

    buckets: dict[tuple, list[int]] = {}
    for index, candidate in enumerate(pool):
        buckets.setdefault(_tolerance_key(candidate), []).append(index)

    def candidate_indices(active: Compound) -> list[int]:
        seen: list[int] = []
        for key in _candidate_keys(active):
            seen.extend(buckets.get(key, ()))
        return seen

    availability = [(len(candidate_indices(a)), i) for i, a in enumerate(actives)]
    availability.sort()

    rng = np.random.default_rng(seed)
    claimed: set[int] = set()
    assignments: dict[str, list[Compound]] = {}
    shortfalls: dict[str, int] = {}

    for position, (_, active_index) in enumerate(availability):
        if position % 500 == 0:
            print(
                f"  matching active {position} / {len(availability)} "
                f"({len(claimed)} decoys claimed)",
                file=sys.stderr,
            )
        active = actives[active_index]
        candidates = [
            i for i in candidate_indices(active) if i not in claimed
            and _within_tolerance(active, pool[i])
        ]
        if not candidates:
            shortfalls[active.chembl_id] = ratio
            continue

        # Rank by normalised distance in the property box; jitter breaks exact
        # ties reproducibly so the choice does not depend on pool ordering.
        active_vector = active.vector()
        distances = np.array(
            [
                np.linalg.norm((pool[i].vector() - active_vector) / _DISTANCE_SCALE)
                for i in candidates
            ]
        )
        distances = distances + rng.uniform(0, 1e-9, size=distances.shape)
        order = np.argsort(distances)

        chosen = [candidates[int(j)] for j in order[:ratio]]
        claimed.update(chosen)
        assignments[active.chembl_id] = [pool[i] for i in chosen]
        if len(chosen) < ratio:
            shortfalls[active.chembl_id] = ratio - len(chosen)

    return assignments, shortfalls


def summarise(label: str, compounds: list[Compound]) -> dict[str, float]:
    """Mean of each matching property, for the metadata sidecar."""
    if not compounds:
        raise ValueError(f"cannot summarise an empty compound set: {label}")
    return {
        field: float(np.mean([getattr(c, field) for c in compounds]))
        for field in PROPERTY_FIELDS
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actives-csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--target-chembl-id", default=DEFAULT_TARGET_CHEMBL_ID)
    parser.add_argument("--pchembl-max", type=float, default=DEFAULT_PCHEMBL_MAX)
    parser.add_argument("--decoy-ratio", type=int, default=DEFAULT_DECOY_RATIO)
    parser.add_argument("--pool-size", type=int, default=DEFAULT_POOL_SIZE)
    parser.add_argument(
        "--pool-bins",
        type=int,
        default=DEFAULT_POOL_BINS,
        help="MW bins used to stratify the pool fetch across the actives' range",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    if not args.actives_csv.is_file():
        raise FileNotFoundError(f"actives CSV not found: {args.actives_csv}")

    print("[1/6] loading actives", file=sys.stderr)
    with args.actives_csv.open(encoding="utf-8") as handle:
        active_rows = list(csv.DictReader(handle))
    if not active_rows:
        raise ValueError(f"actives CSV is empty: {args.actives_csv}")

    # One activity record per assay means the same molecule can appear many
    # times. Matching must be per unique molecule or the ratio is meaningless.
    unique_active_rows = list({row["molecule_chembl_id"]: row for row in active_rows}.values())
    print(
        f"  {len(active_rows)} activity rows -> {len(unique_active_rows)} unique molecules",
        file=sys.stderr,
    )
    actives, active_failures = build_compounds(unique_active_rows, label="actives")
    if not actives:
        raise RuntimeError("no actives survived parsing; cannot build a decoy set")

    print(f"[2/6] fetching measured inactives (pChEMBL <= {args.pchembl_max})", file=sys.stderr)
    inactive_rows = fetch_drd2_activities(
        target_chembl_id=args.target_chembl_id,
        pchembl_max=args.pchembl_max,
        max_records=100000,
    )
    unique_inactive_rows = list(
        {row["molecule_chembl_id"]: row for row in inactive_rows}.values()
    )
    inactives, inactive_failures = build_compounds(
        unique_inactive_rows, label="measured inactives"
    )

    print("[3/6] fetching all DRD2-annotated ids (decoy exclusion list)", file=sys.stderr)
    annotated_rows = fetch_drd2_activities(
        target_chembl_id=args.target_chembl_id,
        max_records=200000,
    )
    annotated_ids = {row["molecule_chembl_id"] for row in annotated_rows}
    print(f"  {len(annotated_ids)} molecules have some DRD2 annotation", file=sys.stderr)

    print(
        f"[4/6] fetching decoy pool ({args.pool_size} target), "
        f"MW-stratified over {args.pool_bins} bins",
        file=sys.stderr,
    )
    pool_rows = fetch_decoy_pool(
        pool_size=args.pool_size,
        active_mw=[c.mw for c in actives],
        n_bins=args.pool_bins,
    )
    pool_rows = [r for r in pool_rows if r["molecule_chembl_id"] not in annotated_ids]
    print(f"  {len(pool_rows)} pool molecules after DRD2 exclusion", file=sys.stderr)
    pool, pool_failures = build_compounds(pool_rows, label="decoy pool")
    if not pool:
        raise RuntimeError("decoy pool is empty after parsing; cannot match")

    print(f"[5/6] property-matching {args.decoy_ratio} decoys per active", file=sys.stderr)
    assignments, shortfalls = match_decoys(
        actives, pool, ratio=args.decoy_ratio, seed=args.seed
    )
    decoys = [d for group in assignments.values() for d in group]
    matched_actives = [a for a in actives if a.chembl_id in assignments]
    n_requested = len(actives) * args.decoy_ratio
    print(
        f"  matched {len(decoys)} decoys for {len(assignments)} actives "
        f"({len(shortfalls)} actives short of the {args.decoy_ratio}x target; "
        f"{n_requested - len(decoys)} decoy slots unfilled)",
        file=sys.stderr,
    )

    print("[6/6] writing outputs", file=sys.stderr)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "chembl_drd2_negatives.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["smiles", "molecule_chembl_id", "source", "matched_active_chembl_id", *PROPERTY_FIELDS]
        )
        for compound in inactives:
            writer.writerow(
                [
                    compound.smiles,
                    compound.chembl_id,
                    "measured_inactive",
                    "",
                    *[getattr(compound, f) for f in PROPERTY_FIELDS],
                ]
            )
        for active_id, group in assignments.items():
            for compound in group:
                writer.writerow(
                    [
                        compound.smiles,
                        compound.chembl_id,
                        "property_matched_decoy",
                        active_id,
                        *[getattr(compound, f) for f in PROPERTY_FIELDS],
                    ]
                )

    meta = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "source": "ChEMBL web API",
        "target_chembl_id": args.target_chembl_id,
        "seed": args.seed,
        "decoy_ratio_requested": args.decoy_ratio,
        "pool_size_requested": args.pool_size,
        "pool_mw_bins": args.pool_bins,
        "tolerances": TOLERANCES,
        "matching_properties": list(PROPERTY_FIELDS),
        "counts": {
            "activity_rows_in": len(active_rows),
            "unique_actives_in": len(unique_active_rows),
            "actives_parsed": len(actives),
            "actives_parse_failures": len(active_failures),
            "measured_inactives_parsed": len(inactives),
            "measured_inactive_parse_failures": len(inactive_failures),
            "drd2_annotated_ids_excluded": len(annotated_ids),
            "pool_fetched": len(pool_rows),
            "pool_parsed": len(pool),
            "pool_parse_failures": len(pool_failures),
            "decoys_matched": len(decoys),
            "decoy_slots_requested": n_requested,
            "decoy_slots_unfilled": n_requested - len(decoys),
            "actives_with_shortfall": len(shortfalls),
            "actives_with_at_least_one_decoy": len(matched_actives),
        },
        "property_means": {
            "actives_all": summarise("actives_all", actives),
            # The like-for-like comparison. Decoys are matched per active, so the
            # only meaningful contrast is against the actives that actually
            # received decoys; comparing against all actives hides a shortfall
            # bias when matching is incomplete.
            "actives_matched": summarise("actives_matched", matched_actives)
            if matched_actives
            else None,
            "property_matched_decoys": summarise("decoys", decoys) if decoys else None,
            "measured_inactives": summarise("inactives", inactives) if inactives else None,
        },
        "property_mean_abs_gap_matched_vs_decoys": (
            {
                field: abs(
                    summarise("actives_matched", matched_actives)[field]
                    - summarise("decoys", decoys)[field]
                )
                for field in PROPERTY_FIELDS
            }
            if matched_actives and decoys
            else None
        ),
        "presumed_inactive_note": (
            "property_matched_decoy rows have no recorded DRD2 activity and are "
            "PRESUMED inactive. This is the standard assumption for decoy sets and "
            "is a known source of label noise."
        ),
        "parse_failures": {
            "actives": active_failures,
            "measured_inactives": inactive_failures,
            "pool": pool_failures[:100],
        },
    }
    meta_path = args.out_dir / "chembl_drd2_negatives.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")

    print(f"wrote {csv_path}")
    print(f"wrote {meta_path}")


if __name__ == "__main__":
    main()
