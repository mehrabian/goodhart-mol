"""Figure generation for generative and oracle metrics.

All plots are written as PNG files. Display-only plotting is not supported —
portfolio artifacts must be files on disk under results/ or experiment figures/.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from goodhart.chem import DescriptorPanel


def _require_outdir(outdir: Path | str) -> Path:
    path = Path(outdir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def plot_property_histograms(
    panels: Sequence[DescriptorPanel],
    outdir: Path | str,
    filename: str = "property_distributions.png",
) -> Path:
    """Histograms of MW, logP, QED, SA, TPSA for a descriptor panel list."""
    if len(panels) == 0:
        raise ValueError("cannot plot property histograms for an empty panel list")

    out = _require_outdir(outdir)
    fields = [
        ("molecular_weight", "Molecular weight (g/mol)"),
        ("logp", "logP"),
        ("qed", "QED"),
        ("sa_score", "SA score (lower = easier)"),
        ("tpsa", "TPSA (Å²)"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    axes_flat = list(axes.ravel())
    for ax, (field, label) in zip(axes_flat, fields, strict=False):
        values = [getattr(panel, field) for panel in panels]
        ax.hist(values, bins=30, color="#3b6ea5", edgecolor="white")
        ax.set_xlabel(label)
        ax.set_ylabel("count")
    for ax in axes_flat[len(fields) :]:
        ax.axis("off")

    fig.suptitle(f"Property distributions (n={len(panels)})")
    fig.tight_layout()
    path = out / filename
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_qed_sa_scatter(
    panels: Sequence[DescriptorPanel],
    outdir: Path | str,
    filename: str = "qed_sa_scatter.png",
) -> Path:
    """Scatter of QED vs SA score."""
    if len(panels) == 0:
        raise ValueError("cannot plot QED/SA scatter for an empty panel list")

    out = _require_outdir(outdir)
    qed = [p.qed for p in panels]
    sa = [p.sa_score for p in panels]

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(qed, sa, s=8, alpha=0.45, color="#3b6ea5")
    ax.set_xlabel("QED (higher is better)")
    ax.set_ylabel("SA score (lower is easier)")
    ax.set_title(f"QED vs SA (n={len(panels)})")
    fig.tight_layout()
    path = out / filename
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_score_histogram(
    scores: Sequence[float],
    outdir: Path | str,
    *,
    xlabel: str,
    title: str,
    filename: str,
) -> Path:
    """Generic score histogram."""
    if len(scores) == 0:
        raise ValueError("cannot plot score histogram for an empty score list")

    out = _require_outdir(outdir)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(list(scores), bins=30, color="#3b6ea5", edgecolor="white")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    ax.set_title(title)
    fig.tight_layout()
    path = out / filename
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_sample_efficiency(
    curves: dict[str, pd.DataFrame],
    outdir: Path | str,
    *,
    filename: str = "sample_efficiency_top10.png",
    ylabel: str = "Top-10 mean oracle score",
    title: str = "Sample efficiency",
) -> Path:
    """Plot top-10 mean score vs oracle calls for one or more arms.

    Each DataFrame must contain columns: oracle_calls, mean, std.
    """
    if len(curves) == 0:
        raise ValueError("curves is empty")

    out = _require_outdir(outdir)
    fig, ax = plt.subplots(figsize=(7, 5))
    for label, frame in curves.items():
        required = {"oracle_calls", "mean", "std"}
        missing = required - set(frame.columns)
        if missing:
            raise KeyError(f"curve {label!r} missing columns: {sorted(missing)}")
        ax.plot(frame["oracle_calls"], frame["mean"], label=label)
        ax.fill_between(
            frame["oracle_calls"],
            frame["mean"] - frame["std"],
            frame["mean"] + frame["std"],
            alpha=0.2,
        )
    ax.set_xlabel("Oracle calls")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    path = out / filename
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
