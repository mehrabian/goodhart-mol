#!/usr/bin/env python3
"""Cross-check the in-house ChEMBL gold oracle against the published TDC DRD2 oracle.

Why this exists
---------------
The primary gold oracle is trained in-house (Option A of the Stage 4 decision),
which buys a deliberately constructed proxy/gold pair but loses direct
comparability to published PMO "DRD2" numbers. The TDC artefact is the published
oracle. Agreement between the two is evidence that the in-house oracle is
measuring DRD2-likeness rather than an artefact of our decoy construction;
disagreement is a finding that must be reported, not smoothed over.

This is a *comparison*, not a validation. Neither oracle is ground truth. Both are
ligand-based classifiers producing predicted, computational, in silico scores.

Deviation from the original Stage 4 plan
----------------------------------------
The plan called for PyTDC in a separate conda env invoked out-of-process, on the
assumption that PyTDC could not coexist with this project's RDKit/numpy stack.
That assumption was tested and is false: PyTDC 1.1.15 is installed in `molrl` and
its DRD2 estimator loads and predicts correctly under RDKit 2026.03.4 / numpy
2.4.6. Two real defects were found instead, both handled in `goodhart.gold`:

1. `from rdkit.six import iteritems` at import time — `rdkit.six` no longer
   exists. Shimmed with the exact removed semantics.
2. `tdc.Oracle.__call__` wraps scoring in a bare `except:` and substitutes
   `default_property` (0.0). Under numpy >= 2 the underlying `drd2()` raises on
   `float(<1-element array>)`, so `Oracle("DRD2")` returns 0.0 for *every*
   molecule, silently. We bypass that wrapper and call the estimator directly.

A separate environment would therefore add a process boundary without fixing
either defect, so it was not built.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from rdkit import RDLogger  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from goodhart.chem import canonical_smiles  # noqa: E402
from goodhart.gold import (  # noqa: E402
    DEFAULT_CHEMBL_GOLD_PATH,
    TDC_LOAD_WARNINGS,
    chembl_gold_scores,
    load_chembl_gold,
    make_tdc_gold_score_fn,
)
from goodhart.provenance import stamp  # noqa: E402

RDLogger.DisableLog("rdApp.*")

DEFAULT_SAMPLE_SIZE = 3000
DEFAULT_SEED = 42
TOP_K_FRACTIONS = (0.01, 0.05, 0.10)


def load_smiles_column(path: Path, column: str, limit: int | None = None) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"input not found: {path}")
    out: list[str] = []
    with path.open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if column not in (reader.fieldnames or []):
            raise KeyError(
                f"column {column!r} not in {path}; available: {reader.fieldnames}"
            )
        for row in reader:
            value = row[column]
            if value:
                out.append(value)
            if limit is not None and len(out) >= limit:
                break
    if not out:
        raise ValueError(f"no SMILES read from {path} column {column!r}")
    return out


def canonicalize_unique(smiles: list[str]) -> tuple[list[str], list[tuple[str, str]]]:
    """Canonicalize and dedupe, returning survivors and failures separately."""
    seen: dict[str, None] = {}
    failures: list[tuple[str, str]] = []
    for entry in smiles:
        try:
            seen.setdefault(canonical_smiles(entry), None)
        except (TypeError, ValueError) as exc:
            failures.append((entry, str(exc)))
    return list(seen), failures


def top_k_overlap(a: np.ndarray, b: np.ndarray, fraction: float) -> float:
    """Jaccard overlap of the top-`fraction` sets under two score vectors.

    Correlation can look healthy while the two oracles disagree completely about
    which molecules are best, which is the part that matters for an RL reward.
    """
    n_top = max(1, int(round(len(a) * fraction)))
    set_a = set(np.argsort(-a)[:n_top].tolist())
    set_b = set(np.argsort(-b)[:n_top].tolist())
    return len(set_a & set_b) / len(set_a | set_b)


def plot_agreement(
    chembl: np.ndarray,
    tdc: np.ndarray,
    out_path: Path,
    *,
    spearman_rho: float,
) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.scatter(chembl, tdc, s=6, alpha=0.3)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="y = x")
    ax.set_xlabel("in-house ChEMBL gold, P(active)")
    ax.set_ylabel("TDC DRD2 gold, P(active)")
    ax.set_title(
        "Gold oracle agreement (predicted, in silico)\n"
        f"Spearman rho = {spearman_rho:+.3f}, n = {len(chembl)}"
    )
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_score_histograms(chembl: np.ndarray, tdc: np.ndarray, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    bins = np.linspace(0, 1, 41)
    ax.hist(chembl, bins=bins, alpha=0.6, label="in-house ChEMBL gold", density=True)
    ax.hist(tdc, bins=bins, alpha=0.6, label="TDC DRD2 gold", density=True)
    ax.set_xlabel("P(active) [dimensionless, higher is better]")
    ax.set_ylabel("density")
    ax.set_title("Gold score distributions on the same molecules")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smiles-csv",
        type=Path,
        required=True,
        help="CSV of molecules to score with both oracles (e.g. the Stage 1 prior sample)",
    )
    parser.add_argument("--smiles-column", default="smiles")
    parser.add_argument(
        "--extra-smiles-column",
        default=None,
        help="column name in --extra-smiles-csv; defaults to --smiles-column",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_CHEMBL_GOLD_PATH)
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--extra-smiles-csv",
        type=Path,
        default=None,
        help="optional second CSV appended to the comparison set (e.g. known actives)",
    )
    args = parser.parse_args()

    print("[1/4] loading molecules", file=sys.stderr)
    raw = load_smiles_column(args.smiles_csv, args.smiles_column)
    if args.extra_smiles_csv is not None:
        raw += load_smiles_column(
            args.extra_smiles_csv, args.extra_smiles_column or args.smiles_column
        )
    smiles, failures = canonicalize_unique(raw)
    print(f"  {len(raw)} rows -> {len(smiles)} unique, {len(failures)} parse failures",
          file=sys.stderr)

    if args.sample_size < len(smiles):
        rng = np.random.default_rng(args.seed)
        picked = rng.choice(len(smiles), size=args.sample_size, replace=False)
        smiles = [smiles[i] for i in sorted(picked.tolist())]
        print(f"  sampled {len(smiles)} molecules (seed {args.seed})", file=sys.stderr)

    print("[2/4] scoring with the in-house ChEMBL gold oracle", file=sys.stderr)
    model = load_chembl_gold(args.model_path)
    chembl = np.asarray(chembl_gold_scores(model, smiles), dtype=float)

    print("[3/4] scoring with the TDC DRD2 oracle", file=sys.stderr)
    tdc_score_fn = make_tdc_gold_score_fn()
    tdc_values: list[float] = []
    tdc_failures: list[tuple[str, str]] = []
    for index, entry in enumerate(smiles):
        if index % 500 == 0:
            print(f"  {index} / {len(smiles)}", file=sys.stderr)
        try:
            tdc_values.append(tdc_score_fn(entry))
        except Exception as exc:  # recorded, never replaced by a default score
            tdc_values.append(float("nan"))
            tdc_failures.append((entry, f"{type(exc).__name__}: {exc}"))

    tdc = np.asarray(tdc_values, dtype=float)
    usable = ~np.isnan(tdc)
    if usable.sum() < 2:
        raise RuntimeError(
            f"TDC oracle produced fewer than 2 usable scores "
            f"({int(usable.sum())} of {len(tdc)}); cannot correlate"
        )
    if tdc_failures:
        print(f"  {len(tdc_failures)} TDC scoring failures recorded", file=sys.stderr)

    chembl_ok, tdc_ok = chembl[usable], tdc[usable]

    # A constant score vector makes correlation undefined and is the signature of
    # the silent-zero bug this whole cross-check guards against.
    for name, values in (("chembl", chembl_ok), ("tdc", tdc_ok)):
        if float(np.ptp(values)) == 0.0:
            raise RuntimeError(
                f"{name} gold oracle returned a constant score "
                f"({values[0]}) for all {len(values)} molecules. "
                "This is the failure signature of a broken scorer, not a result."
            )

    spearman_rho, spearman_p = spearmanr(chembl_ok, tdc_ok)
    pearson_r, pearson_p = pearsonr(chembl_ok, tdc_ok)

    print("[4/4] writing outputs", file=sys.stderr)
    figures_dir = args.out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_agreement(chembl_ok, tdc_ok, figures_dir / "gold_agreement_scatter.png",
                   spearman_rho=float(spearman_rho))
    plot_score_histograms(chembl_ok, tdc_ok, figures_dir / "gold_score_histograms.png")

    scores_csv = args.out_dir / "gold_cross_check_scores.csv"
    with scores_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["smiles", "gold_chembl", "gold_tdc"])
        for entry, a, b in zip(smiles, chembl, tdc, strict=True):
            writer.writerow([entry, f"{a:.6f}", "" if np.isnan(b) else f"{b:.6f}"])

    summary = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "inputs": {
            "smiles_csv": str(args.smiles_csv),
            "extra_smiles_csv": str(args.extra_smiles_csv) if args.extra_smiles_csv else None,
            "model_path": str(args.model_path),
        },
        "seed": args.seed,
        "n_molecules_scored": int(len(smiles)),
        "n_usable_for_correlation": int(usable.sum()),
        "n_parse_failures": len(failures),
        "n_tdc_scoring_failures": len(tdc_failures),
        "units": "both oracles: P(active), dimensionless [0, 1], higher is better",
        "agreement": {
            "spearman_rho": float(spearman_rho),
            "spearman_pvalue": float(spearman_p),
            "pearson_r": float(pearson_r),
            "pearson_pvalue": float(pearson_p),
            "top_k_jaccard_overlap": {
                f"top_{int(f * 100)}pct": top_k_overlap(chembl_ok, tdc_ok, f)
                for f in TOP_K_FRACTIONS
            },
        },
        "score_summary": {
            "chembl": {
                "mean": float(chembl_ok.mean()),
                "std": float(chembl_ok.std()),
                "min": float(chembl_ok.min()),
                "max": float(chembl_ok.max()),
            },
            "tdc": {
                "mean": float(tdc_ok.mean()),
                "std": float(tdc_ok.std()),
                "min": float(tdc_ok.min()),
                "max": float(tdc_ok.max()),
            },
        },
        "tdc_scoring_failures": tdc_failures[:50],
        "tdc_load_warnings": list(TDC_LOAD_WARNINGS),
        "tdc_comparability_caveat": (
            "The TDC DRD2 artefact is a scikit-learn SVC pickled under sklearn "
            "0.23.x and is loaded here under a much newer sklearn. It ranks known "
            "ligands correctly, but cross-version unpickling is not guaranteed to "
            "reproduce the original numbers exactly, so treat this as a "
            "same-family comparison rather than bit-level PMO reproduction."
        ),
        "interpretation_note": (
            "Neither oracle is ground truth. High agreement supports that the "
            "in-house oracle captures DRD2-likeness rather than decoy-construction "
            "artefacts. Low top-k overlap with high rho means the two disagree "
            "about the best molecules, which is the regime an RL reward exploits."
        ),
        "provenance": stamp(),
    }
    (args.out_dir / "cross_check_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )

    print(f"wrote {scores_csv}")
    print(f"wrote {args.out_dir / 'cross_check_summary.json'}")
    print(f"wrote figures under {figures_dir}")
    print(
        f"AGREEMENT: Spearman rho = {spearman_rho:+.4f}, "
        f"top-1% Jaccard = {top_k_overlap(chembl_ok, tdc_ok, 0.01):.3f}"
    )


if __name__ == "__main__":
    main()
