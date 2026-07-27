#!/usr/bin/env python3
"""Train the primary (in-house) DRD2 gold oracle and report how good it is not.

The point of this script is not to produce an impressive AUROC. It is to
*quantify* the gold oracle's quality, because Stage 4 interprets proxy-vs-gold
divergence against this baseline: a proxy diverging from a gold oracle with
scaffold-split AUROC ~0.75 is a much weaker claim than one diverging from a gold
oracle at ~0.95.

Two evaluations are always reported, and the scaffold split is the headline:

- **Random split** — stratified, molecule-level. Optimistic, because close
  analogues of test molecules sit in the training set. Reported for reference and
  for comparability with papers that only report this.
- **Scaffold split** — whole Bemis-Murcko scaffold groups are assigned to one
  side only, so no test scaffold is seen during training. This is the number that
  reflects behaviour on the novel chemotypes an RL agent invents, which is
  exactly the regime the gold oracle will be used in.

The size-detector check
-----------------------
Random decoys would let the classifier learn molecular weight instead of
pharmacology (the DUD-E bias). The decoys are property-matched to mitigate that,
and this script *measures* whether the mitigation held: it reports the Spearman
correlation between gold score and MW/cLogP, and plots it. A large correlation
means the gold oracle is partly a size detector and Stage 4 must say so.

Sign convention (AGENTS.md invariant 9): output is P(active), dimensionless in
[0, 1], **higher is better**. Predicted, computational, in silico.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from rdkit import RDLogger  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from goodhart.chem import (  # noqa: E402
    DEFAULT_FINGERPRINT_BITS,
    DEFAULT_MORGAN_RADIUS,
    mol_from_smiles,
)
from goodhart.gold import featurize_batch  # noqa: E402
from goodhart.metrics import murcko_scaffold_smiles  # noqa: E402
from goodhart.provenance import stamp  # noqa: E402

RDLogger.DisableLog("rdApp.*")

DEFAULT_TEST_FRACTION = 0.2
DEFAULT_SEED = 42
DEFAULT_MODEL = "random_forest"
DEFAULT_MODEL_OUT = Path("data/models/gold_drd2_chembl.joblib")
ENRICHMENT_FRACTIONS = (0.01, 0.05, 0.10)


@dataclass(frozen=True)
class Dataset:
    smiles: list[str]
    labels: np.ndarray
    scaffolds: list[str]
    sources: list[str]
    mw: np.ndarray
    logp: np.ndarray
    contradictory: list[str]
    parse_failures: list[tuple[str, str]]


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"required input not found: {path}")
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"input CSV is empty: {path}")
    return rows


def build_dataset(actives_csv: Path, negatives_csv: Path) -> Dataset:
    """Assemble the labelled set, deduplicating on canonical SMILES.

    Contradictory labels are real, not a bug
    ----------------------------------------
    A molecule can carry pChEMBL >= 6 in one assay and <= 5 in another; dopamine
    itself does. That is genuine assay-to-assay variation, so a molecule that
    appears on both sides has an *ambiguous* label, not a wrong one.

    Such molecules are **excluded and counted**, never resolved by a silent
    precedence rule ("active wins") and never dropped without a record. Training
    on an arbitrary side of a contradiction would put known label noise into the
    oracle that Stage 4 treats as ground truth. The excluded list is returned and
    written to the metrics summary.
    """
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors

    active_rows = _read_csv(actives_csv)
    negative_rows = _read_csv(negatives_csv)

    records: dict[str, dict[str, Any]] = {}
    failures: list[tuple[str, str]] = []
    contradictory: set[str] = set()

    def add(smiles_in: str, label: int, source: str) -> None:
        try:
            mol = mol_from_smiles(smiles_in)
        except (TypeError, ValueError) as exc:
            failures.append((smiles_in, str(exc)))
            return

        canonical = Chem.MolToSmiles(mol)
        existing = records.get(canonical)
        if existing is not None:
            if existing["label"] != label:
                contradictory.add(canonical)
            return
        try:
            scaffold = murcko_scaffold_smiles(mol)
        except ValueError:
            # Acyclic molecules have no Murcko scaffold. Group them together
            # explicitly rather than giving each its own pseudo-scaffold, which
            # would let them straddle a scaffold split.
            scaffold = "<acyclic>"
        records[canonical] = {
            "label": label,
            "source": source,
            "scaffold": scaffold,
            "mw": float(Descriptors.MolWt(mol)),
            "logp": float(Crippen.MolLogP(mol)),
        }

    for row in active_rows:
        add(row["smiles"], 1, "active")
    for row in negative_rows:
        add(row["smiles"], 0, row.get("source") or "negative")

    for canonical in contradictory:
        records.pop(canonical, None)

    if not records:
        raise RuntimeError("no molecules survived parsing; cannot train")

    smiles = list(records)
    print(
        f"  {len(smiles)} unique molecules "
        f"({sum(r['label'] for r in records.values())} active, "
        f"{sum(1 for r in records.values() if r['label'] == 0)} negative), "
        f"{len(contradictory)} excluded for contradictory labels, "
        f"{len(failures)} parse failures",
        file=sys.stderr,
    )
    if contradictory:
        preview = ", ".join(sorted(contradictory)[:5])
        print(f"  contradictory (excluded), first few: {preview}", file=sys.stderr)

    return Dataset(
        smiles=smiles,
        labels=np.array([records[s]["label"] for s in smiles], dtype=int),
        scaffolds=[records[s]["scaffold"] for s in smiles],
        sources=[records[s]["source"] for s in smiles],
        mw=np.array([records[s]["mw"] for s in smiles], dtype=float),
        logp=np.array([records[s]["logp"] for s in smiles], dtype=float),
        contradictory=sorted(contradictory),
        parse_failures=failures,
    )


def scaffold_split_indices(
    scaffolds: list[str], *, test_fraction: float
) -> tuple[np.ndarray, np.ndarray]:
    """Assign whole scaffold groups to train/test (MoleculeNet convention).

    Groups are sorted by size descending so the largest chemotypes land in train,
    which makes the test set the harder, more novel half. Deterministic: the sort
    key breaks ties on the scaffold string, so no RNG is involved.
    """
    if not 0.0 < test_fraction < 1.0:
        raise ValueError(f"test_fraction must be in (0, 1), got {test_fraction}")

    groups: dict[str, list[int]] = defaultdict(list)
    for index, scaffold in enumerate(scaffolds):
        groups[scaffold].append(index)

    ordered = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    n_test_target = int(round(len(scaffolds) * test_fraction))

    train_idx: list[int] = []
    test_idx: list[int] = []
    for _, members in ordered:
        if len(test_idx) + len(members) <= n_test_target:
            test_idx.extend(members)
        else:
            train_idx.extend(members)

    if not test_idx or not train_idx:
        raise RuntimeError(
            f"scaffold split degenerate: {len(train_idx)} train, {len(test_idx)} test. "
            "The scaffold distribution cannot support this test_fraction."
        )
    return np.array(sorted(train_idx)), np.array(sorted(test_idx))


def make_estimator(kind: str, *, seed: int) -> Any:
    """Construct the classifier. No silent default: `kind` must be recognised."""
    if kind == "random_forest":
        return RandomForestClassifier(
            n_estimators=500,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=seed,
            class_weight="balanced_subsample",
        )
    if kind == "logistic":
        return LogisticRegression(
            max_iter=5000,
            C=1.0,
            class_weight="balanced",
            random_state=seed,
        )
    raise ValueError(f"unknown model kind {kind!r}; expected 'random_forest' or 'logistic'")


def enrichment_factor(labels: np.ndarray, scores: np.ndarray, fraction: float) -> float:
    """Fold-enrichment of actives in the top `fraction` of the ranked list.

    EF = (actives in top fraction / molecules in top fraction) / (actives overall
    / molecules overall). EF = 1.0 means no better than random ranking.
    """
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    n_total = len(labels)
    n_top = max(1, int(round(n_total * fraction)))
    base_rate = float(labels.mean())
    if base_rate == 0.0:
        raise ValueError("cannot compute enrichment with zero actives")
    top_indices = np.argsort(-scores)[:n_top]
    return float(labels[top_indices].mean() / base_rate)


def evaluate(
    labels: np.ndarray,
    scores: np.ndarray,
    mw: np.ndarray,
    logp: np.ndarray,
) -> dict[str, Any]:
    """Metrics for one split. Includes the size-detector diagnostics."""
    predictions = (scores >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    mw_rho, mw_p = spearmanr(scores, mw)
    logp_rho, logp_p = spearmanr(scores, logp)

    return {
        "n": int(len(labels)),
        "n_active": int(labels.sum()),
        "n_negative": int((labels == 0).sum()),
        "auroc": float(roc_auc_score(labels, scores)),
        "auprc": float(average_precision_score(labels, scores)),
        "enrichment_factor": {
            f"top_{int(f * 100)}pct": enrichment_factor(labels, scores, f)
            for f in ENRICHMENT_FRACTIONS
        },
        "confusion_at_0.5": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "size_detector_check": {
            "spearman_score_vs_mw": float(mw_rho),
            "spearman_score_vs_mw_pvalue": float(mw_p),
            "spearman_score_vs_logp": float(logp_rho),
            "spearman_score_vs_logp_pvalue": float(logp_p),
            "note": (
                "Large |rho| means the classifier ranks partly on bulk physical "
                "properties rather than structure. Report this alongside any "
                "Stage 4 divergence result."
            ),
        },
    }


def plot_roc(results: dict[str, dict], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    for split_name, payload in results.items():
        fpr, tpr, _ = roc_curve(payload["labels"], payload["scores"])
        auroc = roc_auc_score(payload["labels"], payload["scores"])
        ax.plot(fpr, tpr, label=f"{split_name} (AUROC {auroc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="random")
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title("DRD2 gold oracle ROC\n(predicted in silico bioactivity)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_score_histogram(payload: dict, out_path: Path, *, split_name: str) -> None:
    labels, scores = payload["labels"], payload["scores"]
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    bins = np.linspace(0, 1, 41)
    ax.hist(scores[labels == 0], bins=bins, alpha=0.65, label="negative", density=True)
    ax.hist(scores[labels == 1], bins=bins, alpha=0.65, label="active", density=True)
    ax.set_xlabel("gold score, P(active) [dimensionless, higher is better]")
    ax.set_ylabel("density")
    ax.set_title(f"Gold score distribution by class — {split_name} split")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_score_vs_mw(payload: dict, out_path: Path, *, split_name: str) -> None:
    """The size-detector plot. A visible upward trend is a warning, not a result."""
    labels, scores, mw = payload["labels"], payload["scores"], payload["mw"]
    rho, _ = spearmanr(scores, mw)
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    for value, name in ((0, "negative"), (1, "active")):
        mask = labels == value
        ax.scatter(mw[mask], scores[mask], s=6, alpha=0.35, label=name)
    ax.set_xlabel("molecular weight (g/mol)")
    ax.set_ylabel("gold score, P(active)")
    ax.set_title(
        f"Size-detector check — {split_name} split\n"
        f"Spearman(score, MW) = {rho:+.3f}"
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_calibration(payload: dict, out_path: Path, *, split_name: str) -> None:
    labels, scores = payload["labels"], payload["scores"]
    n_bins = 10
    true_frac, pred_mean = calibration_curve(labels, scores, n_bins=n_bins, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    ax.plot(pred_mean, true_frac, "o-", label="observed")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfectly calibrated")
    ax.set_xlabel("mean predicted P(active)")
    ax.set_ylabel("observed fraction active")
    ax.set_title(f"Calibration — {split_name} split ({n_bins} quantile bins)")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actives-csv", type=Path, required=True)
    parser.add_argument("--negatives-csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_OUT)
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=("random_forest", "logistic"))
    parser.add_argument("--radius", type=int, default=DEFAULT_MORGAN_RADIUS)
    parser.add_argument("--n-bits", type=int, default=DEFAULT_FINGERPRINT_BITS)
    parser.add_argument("--test-fraction", type=float, default=DEFAULT_TEST_FRACTION)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    out_dir = args.out_dir
    figures_dir = out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] building labelled dataset", file=sys.stderr)
    data = build_dataset(args.actives_csv, args.negatives_csv)
    if data.labels.sum() == 0 or (data.labels == 0).sum() == 0:
        raise RuntimeError("dataset has only one class; cannot train a classifier")

    print(f"[2/5] featurizing (Morgan counts r={args.radius}, {args.n_bits} bits)", file=sys.stderr)
    features = featurize_batch(data.smiles, radius=args.radius, n_bits=args.n_bits)
    print(f"  feature matrix {features.shape}", file=sys.stderr)

    print("[3/5] evaluating on both splits", file=sys.stderr)
    splits: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    rnd_train, rnd_test = train_test_split(
        np.arange(len(data.smiles)),
        test_size=args.test_fraction,
        random_state=args.seed,
        stratify=data.labels,
    )
    splits["random"] = (np.sort(rnd_train), np.sort(rnd_test))
    splits["scaffold"] = scaffold_split_indices(
        data.scaffolds, test_fraction=args.test_fraction
    )

    metrics: dict[str, Any] = {}
    payloads: dict[str, dict] = {}
    for split_name, (train_idx, test_idx) in splits.items():
        estimator = make_estimator(args.model, seed=args.seed)
        estimator.fit(features[train_idx], data.labels[train_idx])
        positive = list(estimator.classes_).index(1)
        scores = estimator.predict_proba(features[test_idx])[:, positive]

        payloads[split_name] = {
            "labels": data.labels[test_idx],
            "scores": scores,
            "mw": data.mw[test_idx],
        }
        metrics[split_name] = evaluate(
            data.labels[test_idx], scores, data.mw[test_idx], data.logp[test_idx]
        )
        metrics[split_name]["n_train"] = int(len(train_idx))
        metrics[split_name]["n_test_scaffolds"] = len(
            {data.scaffolds[i] for i in test_idx}
        )
        print(
            f"  {split_name:9s} AUROC {metrics[split_name]['auroc']:.4f}  "
            f"AUPRC {metrics[split_name]['auprc']:.4f}  "
            f"EF@1% {metrics[split_name]['enrichment_factor']['top_1pct']:.2f}  "
            f"Spearman(score,MW) "
            f"{metrics[split_name]['size_detector_check']['spearman_score_vs_mw']:+.3f}",
            file=sys.stderr,
        )

    print("[4/5] fitting the shipped model on all data", file=sys.stderr)
    # The shipped gold oracle uses every labelled molecule. The metrics above are
    # what characterise it; refitting on everything is standard and is recorded
    # in the metadata so nobody mistakes the reported AUROC for in-sample.
    final_estimator = make_estimator(args.model, seed=args.seed)
    final_estimator.fit(features, data.labels)

    metadata = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "purpose": "Primary in-house DRD2 gold oracle (Stage 4).",
        "output": "P(active), dimensionless [0, 1], higher is better. Predicted, in silico.",
        "model_kind": args.model,
        "featurization": {
            "type": "morgan_count_fingerprint",
            "radius": args.radius,
            "n_bits": args.n_bits,
        },
        "seed": args.seed,
        "test_fraction": args.test_fraction,
        "inputs": {
            "actives_csv": str(args.actives_csv),
            "negatives_csv": str(args.negatives_csv),
        },
        "dataset": {
            "n_unique_molecules": len(data.smiles),
            "n_active": int(data.labels.sum()),
            "n_negative": int((data.labels == 0).sum()),
            "n_scaffolds": len(set(data.scaffolds)),
            "negative_sources": {
                source: sum(1 for s in data.sources if s == source)
                for source in sorted(set(data.sources))
            },
            "n_excluded_contradictory_labels": len(data.contradictory),
            "excluded_contradictory_smiles": data.contradictory,
            "n_parse_failures": len(data.parse_failures),
            "contradictory_label_note": (
                "These molecules had pChEMBL >= 6 in one DRD2 assay and <= 5 in "
                "another. Excluded rather than assigned an arbitrary label, so "
                "known-ambiguous data does not enter the gold oracle."
            ),
        },
        "metrics": metrics,
        "shipped_model_note": (
            "Estimator was refit on 100% of the labelled data after evaluation. "
            "Use metrics.scaffold as the honest performance estimate."
        ),
        "provenance": stamp(),
    }

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    import joblib

    joblib.dump(
        {
            "estimator": final_estimator,
            "radius": args.radius,
            "n_bits": args.n_bits,
            "metadata": metadata,
        },
        args.model_out,
    )
    print(f"  wrote {args.model_out}", file=sys.stderr)

    print("[5/5] writing metrics and figures", file=sys.stderr)
    (out_dir / "metrics_summary.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )
    plot_roc(payloads, figures_dir / "gold_roc_curves.png")
    for split_name, payload in payloads.items():
        plot_score_histogram(
            payload, figures_dir / f"gold_score_hist_{split_name}.png", split_name=split_name
        )
        plot_score_vs_mw(
            payload, figures_dir / f"gold_score_vs_mw_{split_name}.png", split_name=split_name
        )
        plot_calibration(
            payload, figures_dir / f"gold_calibration_{split_name}.png", split_name=split_name
        )

    print(f"wrote {out_dir / 'metrics_summary.json'}")
    print(f"wrote figures under {figures_dir}")
    print(
        f"HEADLINE (scaffold split): AUROC {metrics['scaffold']['auroc']:.4f}, "
        f"EF@1% {metrics['scaffold']['enrichment_factor']['top_1pct']:.2f}"
    )


if __name__ == "__main__":
    main()
