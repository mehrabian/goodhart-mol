"""Aggregate Stage 2 seeds into the headline AUC top-k metric and a mean+-std figure.

Headline metric (AGENTS.md §1): AUC of top-k mean property value vs. oracle
calls, normalized to the full oracle budget with hold-last padding. See
`goodhart.efficiency` for the exact convention and units.

AUC is computed per seed over that seed's **full** curve, then averaged across
seeds as mean +- std (AGENTS.md invariant 6). It is not computed on the
downsampled plotting grid — the grid exists only for the figure.

By default each seed's committed `sample_efficiency.csv` is re-derived from that
seed's `oracle_calls.jsonl` and the two are required to agree. A disagreement is
a tracker/curve bug and aborts the run rather than being reported.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from goodhart.efficiency import (  # noqa: E402
    PMO_ORACLE_BUDGET,
    auc_top_k,
    mean_std,
    read_oracle_log_scores,
    top_k_curve,
)
from goodhart.plots import plot_sample_efficiency  # noqa: E402

CURVE_AGREEMENT_TOL = 1e-9


def load_seed_curve(seed_dir: Path) -> pd.DataFrame:
    csv_path = seed_dir / "sample_efficiency.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)
    frame = pd.read_csv(csv_path)
    missing = {"oracle_calls", "top10_mean"} - set(frame.columns)
    if missing:
        raise KeyError(f"{csv_path} missing columns: {sorted(missing)}")
    return frame


def verify_curve_against_log(
    seed_dir: Path,
    frame: pd.DataFrame,
    *,
    oracle: str,
    higher_is_better: bool,
    top_k: int,
) -> float:
    """Re-derive the curve from the oracle log; return the max abs disagreement.

    Raises if the committed CSV and the log-derived curve disagree beyond
    `CURVE_AGREEMENT_TOL`, or if their lengths differ at all.
    """
    log_path = seed_dir / "oracle_calls.jsonl"
    scores = read_oracle_log_scores(log_path, oracle=oracle)
    curve = top_k_curve(scores, k=top_k, higher_is_better=higher_is_better)

    csv_values = [float(v) for v in frame["top10_mean"]]
    if curve.n_points != len(csv_values):
        raise ValueError(
            f"{seed_dir}: curve length mismatch between "
            f"oracle_calls.jsonl ({curve.n_points} budget-consuming calls) and "
            f"sample_efficiency.csv ({len(csv_values)} rows). "
            f"Treat this as a tracker bug (AGENTS.md §5)."
        )

    max_diff = max(abs(a - b) for a, b in zip(curve.top_k_mean, csv_values, strict=True))
    if max_diff > CURVE_AGREEMENT_TOL:
        raise ValueError(
            f"{seed_dir}: committed sample_efficiency.csv disagrees with the curve "
            f"re-derived from oracle_calls.jsonl by {max_diff:.3e} "
            f"(tolerance {CURVE_AGREEMENT_TOL:.0e}). Not reporting a metric over "
            f"artifacts that do not agree."
        )
    return max_diff


def aggregate_for_plot(frame: pd.DataFrame, grid: np.ndarray) -> pd.DataFrame:
    """Downsample seeds onto a shared call grid for the mean+-std band.

    Plot-only. The headline AUC never uses this grid.
    """
    rows = []
    for calls in grid:
        values = []
        for _, seed_frame in frame.groupby("seed_dir"):
            # nearest oracle_calls <= calls
            eligible = seed_frame[seed_frame["oracle_calls"] <= calls]
            if len(eligible) == 0:
                continue
            values.append(float(eligible.iloc[-1]["top10_mean"]))
        if len(values) == 0:
            continue
        rows.append(
            {
                "oracle_calls": int(calls),
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "n_seeds": len(values),
            }
        )
    if not rows:
        raise ValueError("aggregation produced no rows")
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm-dir", type=Path, required=True, help="e.g. experiments/stage2-drd2-qed"
    )
    parser.add_argument("--label", type=str, required=True)
    parser.add_argument(
        "--oracle",
        type=str,
        required=True,
        help="oracle name as recorded in oracle_calls.jsonl, e.g. qed",
    )
    direction = parser.add_mutually_exclusive_group(required=True)
    direction.add_argument(
        "--higher-is-better",
        dest="higher_is_better",
        action="store_true",
        help="QED, Tanimoto (dimensionless 0-1)",
    )
    direction.add_argument(
        "--lower-is-better",
        dest="higher_is_better",
        action="store_false",
        help="Vina-family docking scores (kcal/mol, negative-is-better)",
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument(
        "--budget",
        type=int,
        default=PMO_ORACLE_BUDGET,
        help="oracle-call budget the AUC is normalized to (default: PMO 10,000)",
    )
    parser.add_argument(
        "--no-verify-log",
        dest="verify_log",
        action="store_false",
        help="skip re-deriving each curve from oracle_calls.jsonl (not recommended)",
    )
    args = parser.parse_args()

    seed_dirs = sorted(p for p in args.arm_dir.glob("seed-*") if p.is_dir())
    if len(seed_dirs) < 3:
        raise RuntimeError(f"expected >=3 seed dirs under {args.arm_dir}, found {len(seed_dirs)}")

    frames = []
    per_seed: list[dict[str, object]] = []
    for seed_dir in seed_dirs:
        frame = load_seed_curve(seed_dir)

        verification: float | None = None
        if args.verify_log:
            verification = verify_curve_against_log(
                seed_dir,
                frame,
                oracle=args.oracle,
                higher_is_better=args.higher_is_better,
                top_k=args.top_k,
            )

        calls = [int(c) for c in frame["oracle_calls"]]
        values = [float(v) for v in frame["top10_mean"]]
        auc = auc_top_k(calls, values, budget=args.budget)
        per_seed.append(
            {
                "seed_dir": seed_dir.name,
                f"auc_top{args.top_k}": auc,
                "final_top10_mean": values[-1],
                "oracle_calls_used": calls[-1],
                "budget_fraction_used": calls[-1] / args.budget,
                "curve_vs_log_max_abs_diff": verification,
            }
        )

        frame = frame.copy()
        frame["seed_dir"] = seed_dir.name
        frames.append(frame)

    frame_all = pd.concat(frames, ignore_index=True)
    max_calls = int(frame_all["oracle_calls"].max())
    grid = np.unique(np.linspace(max(1, max_calls // 50), max_calls, num=50, dtype=int))
    agg = aggregate_for_plot(frame_all, grid)

    auc_values = [float(entry[f"auc_top{args.top_k}"]) for entry in per_seed]
    auc_mean, auc_std = mean_std(auc_values)
    final_values = [float(entry["final_top10_mean"]) for entry in per_seed]
    final_mean, final_std = mean_std(final_values)

    out_dir = args.arm_dir / "aggregate"
    out_dir.mkdir(parents=True, exist_ok=True)
    agg.to_csv(out_dir / "sample_efficiency_mean_std.csv", index=False)
    pd.DataFrame(per_seed).to_csv(out_dir / "auc_per_seed.csv", index=False)

    plot_sample_efficiency(
        {args.label: agg},
        out_dir / "figures",
        filename="sample_efficiency_top10.png",
        ylabel=f"Top-{args.top_k} mean {args.label}",
        title=(
            f"{args.label} sample efficiency ({len(seed_dirs)} seeds)\n"
            f"AUC top-{args.top_k} @ {args.budget:,} calls = {auc_mean:.4f} +- {auc_std:.4f}"
        ),
    )

    summary = {
        "label": args.label,
        "oracle": args.oracle,
        "higher_is_better": args.higher_is_better,
        "n_seeds": len(seed_dirs),
        "top_k": args.top_k,
        "auc_budget": args.budget,
        "auc_normalization": "hold-last padding to full budget; units = property units",
        f"auc_top{args.top_k}_mean": auc_mean,
        f"auc_top{args.top_k}_std": auc_std,
        f"auc_top{args.top_k}_per_seed": auc_values,
        "final_mean": final_mean,
        "final_std": final_std,
        "max_oracle_calls": max_calls,
        "curve_verified_against_oracle_log": bool(args.verify_log),
    }
    (out_dir / "metrics_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
