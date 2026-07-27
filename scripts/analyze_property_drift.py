"""Do unoptimized properties degrade while an optimized proxy improves?

This is the cheapest available probe of the repo's central question, and it needs
no gold oracle and no docking. Every molecule the Stage 2 agents generated is
already recorded in call order in `oracle_calls.jsonl`, so the drift of
properties that were *never in the reward* can be measured retrospectively.

Read this carefully for what it is and is not:

- It is NOT the proxy-vs-gold over-optimization result. There is no held-out
  bioactivity oracle here. Nothing in this script licenses a Goodhart claim.
- It IS evidence about whether optimizing one cheap objective drags unmeasured
  drug-likeness properties in a bad direction, which is the same *mechanism*
  measured against a weaker standard.

The QED arm doubles as a control: QED was in its reward, so QED should improve
there. If QED also improves in the Tanimoto arm there is no drift to report; if
it falls, that is the effect.

All descriptors come from `goodhart.chem.describe`, which is version-pinned and
covered by golden-value tests. Parse failures are counted and reported, never
dropped (invariant 7).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from goodhart.chem import describe, parse_smiles  # noqa: E402
from goodhart.efficiency import bin_by_calls, read_oracle_log_scores  # noqa: E402

# arm dir name -> (oracle name in the JSONL, human label, was this property in the reward?)
ARMS = {
    "stage2-drd2-qed": ("qed", "QED arm (QED was optimized)"),
    "stage2-drd2-tanimoto-risperidone": (
        "tanimoto_risperidone",
        "Tanimoto arm (QED was NOT optimized)",
    ),
}

# descriptor field -> (axis label, was it ever in any Stage 2 reward?)
TRACKED = {
    "qed": "QED (0-1, higher better)",
    "molecular_weight": "Molecular weight (g/mol)",
    "logp": "logP (Crippen)",
    "sa_score": "SA score (1-10, lower = easier)",
}


def read_log_smiles(log_path: Path, *, oracle: str) -> list[str]:
    """Canonical SMILES in call-index order for budget-consuming calls only.

    Mirrors `read_oracle_log_scores` exactly so the SMILES list and the score
    list are index-aligned; the contiguity check there is the guard.
    """
    records: list[tuple[int, str]] = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("oracle") != oracle:
            continue
        if record.get("cache_hit") or not record.get("success"):
            continue
        records.append((int(record["call_index"]), str(record["smiles"])))
    records.sort(key=lambda item: item[0])
    return [smiles for _, smiles in records]


def _cache_path(cache_dir: Path, arm_name: str, seed_name: str) -> Path:
    return cache_dir / f"{arm_name}__{seed_name}__descriptors.csv"


def _read_cache(path: Path) -> tuple[list[int], dict[str, list[float]], int] | None:
    """Load a cached descriptor series, or None if absent/unusable.

    A cache miss recomputes; a corrupt cache raises rather than silently
    producing a partial series.
    """
    if not path.is_file():
        return None
    calls: list[int] = []
    series: dict[str, list[float]] = {field: [] for field in TRACKED}
    n_failed = 0
    with path.open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = ({"oracle_call", "n_parse_failures", *TRACKED}) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing columns {sorted(missing)}; delete it to rebuild")
        for row in reader:
            calls.append(int(row["oracle_call"]))
            n_failed = int(row["n_parse_failures"])
            for field in TRACKED:
                series[field].append(float(row[field]))
    if not calls:
        raise ValueError(f"{path} is empty; delete it to rebuild")
    return calls, series, n_failed


def _write_cache(
    path: Path, calls: list[int], series: dict[str, list[float]], n_failed: int
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["oracle_call", "n_parse_failures", *TRACKED])
        for index, call in enumerate(calls):
            writer.writerow([call, n_failed, *(series[field][index] for field in TRACKED)])


def descriptors_for_seed(
    seed_dir: Path, *, oracle: str
) -> tuple[list[int], dict[str, list[float]], int]:
    """Per-call descriptor series for one seed. Returns (calls, {field: values}, n_failed)."""
    log_path = seed_dir / "oracle_calls.jsonl"
    smiles = read_log_smiles(log_path, oracle=oracle)
    scores = read_oracle_log_scores(log_path, oracle=oracle)
    if len(smiles) != len(scores):
        raise ValueError(
            f"{seed_dir}: SMILES/score length mismatch ({len(smiles)} vs {len(scores)})"
        )

    parsed = parse_smiles(smiles)
    failed_indices = {failure.index for failure in parsed.failures}
    calls: list[int] = []
    series: dict[str, list[float]] = {field: [] for field in TRACKED}

    molecule_iter = iter(parsed.molecules)
    for index in range(len(smiles)):
        if index in failed_indices:
            continue
        panel = describe(next(molecule_iter))
        calls.append(index + 1)  # call indices are 1-based
        for field in TRACKED:
            series[field].append(float(getattr(panel, field)))

    return calls, series, len(parsed.failures)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments-dir", type=Path, default=ROOT / "experiments")
    parser.add_argument(
        "--outdir", type=Path, default=ROOT / "experiments" / "stage2-property-drift"
    )
    parser.add_argument("--n-bins", type=int, default=25)
    parser.add_argument(
        "--seeds", type=str, default="", help="comma-separated seed dir names; default all"
    )
    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="recompute descriptors even if a cache file exists",
    )
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    wanted = {s.strip() for s in args.seeds.split(",") if s.strip()}

    # arm -> field -> list of per-seed binned series
    binned: dict[str, dict[str, list[list[dict]]]] = {}
    summary: dict[str, dict] = {}

    for arm_name, (oracle, label) in ARMS.items():
        arm_dir = args.experiments_dir / arm_name
        seed_dirs = sorted(p for p in arm_dir.glob("seed-*") if p.is_dir())
        if wanted:
            seed_dirs = [p for p in seed_dirs if p.name in wanted]
        if not seed_dirs:
            raise FileNotFoundError(f"no seed dirs found under {arm_dir}")

        binned[arm_name] = {field: [] for field in TRACKED}
        per_seed_summary = []

        for seed_dir in seed_dirs:
            cache_path = _cache_path(args.outdir / "cache", arm_name, seed_dir.name)
            cached = None if args.rebuild_cache else _read_cache(cache_path)
            if cached is not None:
                calls, series, n_failed = cached
                origin = "cached"
            else:
                calls, series, n_failed = descriptors_for_seed(seed_dir, oracle=oracle)
                _write_cache(cache_path, calls, series, n_failed)
                origin = "computed"
            print(
                f"{seed_dir.name} [{arm_name}]: {len(calls)} molecules, "
                f"{n_failed} parse failures ({origin})"
            )

            row: dict[str, object] = {
                "seed_dir": seed_dir.name,
                "n_molecules": len(calls),
                "n_parse_failures": n_failed,
            }
            for field in TRACKED:
                bins = bin_by_calls(calls, series[field], n_bins=args.n_bins)
                binned[arm_name][field].append(bins)
                row[f"{field}_first_bin_mean"] = bins[0]["mean"]
                row[f"{field}_last_bin_mean"] = bins[-1]["mean"]
                row[f"{field}_delta"] = bins[-1]["mean"] - bins[0]["mean"]
            per_seed_summary.append(row)

            with (args.outdir / f"{arm_name}_{seed_dir.name}_binned.csv").open(
                "w", newline="", encoding="utf-8"
            ) as handle:
                writer = csv.writer(handle)
                writer.writerow(["field", "call_mid", "n", "mean", "std"])
                for field in TRACKED:
                    for entry in bin_by_calls(calls, series[field], n_bins=args.n_bins):
                        writer.writerow(
                            [field, entry["call_mid"], entry["n"], entry["mean"], entry["std"]]
                        )

        summary[arm_name] = {"label": label, "oracle": oracle, "per_seed": per_seed_summary}

    # Figure: one panel per tracked property, both arms overlaid, mean across seeds.
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    colors = {"stage2-drd2-qed": "#3b6ea5", "stage2-drd2-tanimoto-risperidone": "#d1662a"}

    for ax, (field, ylabel) in zip(axes.ravel(), TRACKED.items(), strict=True):
        for arm_name, per_seed_bins in binned.items():
            all_bins = per_seed_bins[field]
            n_bins = min(len(b) for b in all_bins)
            mids = [all_bins[0][i]["call_mid"] for i in range(n_bins)]
            means = [sum(b[i]["mean"] for b in all_bins) / len(all_bins) for i in range(n_bins)]
            ax.plot(mids, means, label=ARMS[arm_name][1], color=colors[arm_name])
        ax.set_xlabel("Oracle calls")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)

    axes.ravel()[0].legend(fontsize=8)
    fig.suptitle(
        "Stage 2: drift of drug-likeness properties vs. oracle calls (mean of 3 seeds)\n"
        "Predicted / computational descriptors. Not a gold-oracle result — no bioactivity model here."
    )
    fig.tight_layout()
    figure_path = args.outdir / "property_drift.png"
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)

    (args.outdir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"\nwrote {figure_path}")
    print(f"wrote {args.outdir / 'summary.json'}")


if __name__ == "__main__":
    main()
