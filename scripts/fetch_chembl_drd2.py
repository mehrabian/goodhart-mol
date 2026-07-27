"""Fetch a versioned ChEMBL DRD2 active set for novelty computation.

Writes a CSV and a JSON sidecar with the exact query parameters so novelty
numbers remain auditable. Fails loudly if the download returns zero molecules.
"""

from __future__ import annotations

import argparse
import csv
import json
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

# ChEMBL target CHEMBL217 = Dopamine D2 receptor (Homo sapiens)
DEFAULT_TARGET_CHEMBL_ID = "CHEMBL217"
DEFAULT_PCHEMBL_MIN = 6.0
DEFAULT_MAX_RECORDS = 5000


def fetch_chembl_drd2_actives(
    *,
    target_chembl_id: str = DEFAULT_TARGET_CHEMBL_ID,
    pchembl_min: float = DEFAULT_PCHEMBL_MIN,
    max_records: int = DEFAULT_MAX_RECORDS,
) -> list[dict[str, str | float]]:
    """Download DRD2 actives from the ChEMBL web API."""
    if max_records <= 0:
        raise ValueError(f"max_records must be positive, got {max_records}")

    base = "https://www.ebi.ac.uk/chembl/api/data/activity.json"
    rows: list[dict[str, str | float]] = []
    offset = 0
    page_size = min(1000, max_records)

    while len(rows) < max_records:
        params = {
            "target_chembl_id": target_chembl_id,
            "pchembl_value__gte": str(pchembl_min),
            "limit": str(page_size),
            "offset": str(offset),
        }
        url = f"{base}?{urllib.parse.urlencode(params)}"
        with urllib.request.urlopen(url, timeout=120) as response:
            payload = json.loads(response.read().decode("utf-8"))

        activities = payload.get("activities") or []
        if len(activities) == 0:
            break

        for activity in activities:
            smiles = activity.get("canonical_smiles")
            if not smiles:
                continue
            rows.append(
                {
                    "smiles": smiles,
                    "molecule_chembl_id": activity.get("molecule_chembl_id") or "",
                    "pchembl_value": (
                        float(activity["pchembl_value"])
                        if activity.get("pchembl_value") is not None
                        else float("nan")
                    ),
                    "assay_chembl_id": activity.get("assay_chembl_id") or "",
                }
            )
            if len(rows) >= max_records:
                break

        offset += page_size
        page_meta = payload.get("page_meta") or {}
        if not page_meta.get("next"):
            break

    if len(rows) == 0:
        raise RuntimeError(
            f"ChEMBL query returned zero actives for {target_chembl_id} "
            f"with pchembl >= {pchembl_min}"
        )
    return rows


def write_reference_set(
    out_dir: Path | str,
    *,
    target_chembl_id: str = DEFAULT_TARGET_CHEMBL_ID,
    pchembl_min: float = DEFAULT_PCHEMBL_MIN,
    max_records: int = DEFAULT_MAX_RECORDS,
) -> tuple[Path, Path]:
    """Write CSV + JSON metadata. Returns (csv_path, meta_path)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = fetch_chembl_drd2_actives(
        target_chembl_id=target_chembl_id,
        pchembl_min=pchembl_min,
        max_records=max_records,
    )

    csv_path = out / "chembl_drd2_actives.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["smiles", "molecule_chembl_id", "pchembl_value", "assay_chembl_id"],
        )
        writer.writeheader()
        writer.writerows(rows)

    meta = {
        "source": "ChEMBL web API",
        "api_base": "https://www.ebi.ac.uk/chembl/api/data/activity.json",
        "target_chembl_id": target_chembl_id,
        "target_name": "Dopamine D2 receptor (Homo sapiens)",
        "pchembl_min": pchembl_min,
        "max_records": max_records,
        "n_records_written": len(rows),
        "fetched_at_utc": datetime.now(UTC).isoformat(),
    }
    meta_path = out / "chembl_drd2_actives.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    return csv_path, meta_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="directory for chembl_drd2_actives.csv and sidecar metadata",
    )
    parser.add_argument("--target-chembl-id", default=DEFAULT_TARGET_CHEMBL_ID)
    parser.add_argument("--pchembl-min", type=float, default=DEFAULT_PCHEMBL_MIN)
    parser.add_argument("--max-records", type=int, default=DEFAULT_MAX_RECORDS)
    args = parser.parse_args()

    csv_path, meta_path = write_reference_set(
        args.out_dir,
        target_chembl_id=args.target_chembl_id,
        pchembl_min=args.pchembl_min,
        max_records=args.max_records,
    )
    print(f"wrote {csv_path}")
    print(f"wrote {meta_path}")


if __name__ == "__main__":
    main()
