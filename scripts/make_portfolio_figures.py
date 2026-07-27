"""Regenerate the README / portfolio figures from committed aggregate artifacts.

The README's lead figure previously had no committed generator, so it could not
be reproduced or kept in sync with the metrics. This script rebuilds it from
each arm's `aggregate/sample_efficiency_mean_std.csv` and
`aggregate/metrics_summary.json`, and stamps the headline AUC into the title so
the figure and the reported number cannot drift apart.

Run `scripts/aggregate_stage2.py` for every arm first — this script only reads
aggregate outputs and never recomputes a metric itself.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from goodhart.plots import plot_sample_efficiency  # noqa: E402

# arm directory name -> (curve label, output filename stem)
STAGE2_ARMS = {
    "stage2-drd2-qed": ("QED", "stage2_qed_sample_efficiency.png"),
    "stage2-drd2-tanimoto-risperidone": (
        "Tanimoto to risperidone",
        "stage2_tanimoto_sample_efficiency.png",
    ),
}


def load_arm(arm_dir: Path) -> tuple[pd.DataFrame, dict]:
    aggregate_dir = arm_dir / "aggregate"
    curve_path = aggregate_dir / "sample_efficiency_mean_std.csv"
    summary_path = aggregate_dir / "metrics_summary.json"
    for path in (curve_path, summary_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} is missing; run scripts/aggregate_stage2.py for {arm_dir} first"
            )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    top_k = int(summary["top_k"])
    for key in (f"auc_top{top_k}_mean", f"auc_top{top_k}_std", "auc_budget", "n_seeds"):
        if key not in summary:
            raise KeyError(
                f"{summary_path} has no {key!r}; regenerate it with the current "
                f"scripts/aggregate_stage2.py"
            )
    return pd.read_csv(curve_path), summary


def auc_caption(summary: dict) -> str:
    top_k = int(summary["top_k"])
    return (
        f"AUC top-{top_k} @ {int(summary['auc_budget']):,} calls = "
        f"{summary[f'auc_top{top_k}_mean']:.4f} +- {summary[f'auc_top{top_k}_std']:.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments-dir", type=Path, default=ROOT / "experiments")
    parser.add_argument("--outdir", type=Path, default=ROOT / "results" / "portfolio" / "figures")
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)

    curves: dict[str, pd.DataFrame] = {}
    captions: list[str] = []
    n_seeds: set[int] = set()

    for arm_name, (label, filename) in STAGE2_ARMS.items():
        arm_dir = args.experiments_dir / arm_name
        frame, summary = load_arm(arm_dir)
        curves[label] = frame
        captions.append(f"{label} — {auc_caption(summary)}")
        n_seeds.add(int(summary["n_seeds"]))

        # Per-arm figure: reuse the one aggregate_stage2.py already produced so
        # there is exactly one generator per figure.
        source = arm_dir / "aggregate" / "figures" / "sample_efficiency_top10.png"
        if not source.is_file():
            raise FileNotFoundError(source)
        shutil.copyfile(source, args.outdir / filename)
        print(f"copied {source} -> {args.outdir / filename}")

    if len(n_seeds) != 1:
        raise ValueError(f"arms disagree on seed count: {sorted(n_seeds)}")

    combined = plot_sample_efficiency(
        curves,
        args.outdir,
        filename="stage2_both_arms_sample_efficiency.png",
        ylabel="Top-10 mean oracle score (dimensionless, 0-1)",
        # One caption per line: a single-line title overflows the axes width.
        title=(
            f"Stage 2 cheap-oracle sample efficiency, DRD2 ({n_seeds.pop()} seeds)\n"
            + "\n".join(captions)
        ),
    )
    print(f"wrote {combined}")


if __name__ == "__main__":
    main()
