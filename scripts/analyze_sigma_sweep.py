#!/usr/bin/env python3
"""Analyze the sigma/KL sweep: the Goodhart divergence figure.

The claim under test
--------------------
As sigma (optimization pressure against the prior) increases, proxy performance
should rise monotonically. Gold performance should rise, peak, and then fall,
because past some pressure the agent buys proxy score with structure the gold
oracle does not reward. The sigma at which gold turns over while proxy is still
climbing is the over-optimization point, and its existence is the headline claim.

What is reported per (arm, sigma) cell, averaged over seeds:

- `proxy_auc_top10`         AUC of the optimized proxy. Expected monotone in sigma.
- `gold_of_proxy_auc_top10` AUC of gold evaluated on the proxy-selected top-10.
                            The over-optimization signal.
- `gold_auc_top10`          AUC of gold over everything generated. Separates "the
                            agent stopped finding good molecules" from "the proxy
                            stopped picking them" — if this holds up while
                            gold_of_proxy falls, the failure is *selection*, which
                            is Goodhart proper rather than degraded generation.
- `n_scaffolds_top100_by_proxy` Unique Bemis-Murcko scaffolds among the 100
                            highest-proxy molecules. Mode collapse indicator: high
                            sigma is expected to shrink it.

Honest reading of a null result: if gold never turns over across a 32x sigma
range, the QED/Tanimoto proxies are simply not exploitable at this budget, and
that is a real (publishable, unglamorous) finding about these proxies — not
evidence that reward over-optimization does not occur in general.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from rdkit import RDLogger  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from goodhart.chem import mol_from_smiles  # noqa: E402
from goodhart.efficiency import DEFAULT_TOP_K, PMO_ORACLE_BUDGET, mean_std  # noqa: E402
from goodhart.gold import DEFAULT_CHEMBL_GOLD_PATH, load_chembl_gold  # noqa: E402
from goodhart.gold_scoring import (  # noqa: E402
    read_log_smiles,
    score_run_with_gold,
    seeds_on_common_grid,
)
from goodhart.metrics import murcko_scaffold_smiles  # noqa: E402
from goodhart.provenance import stamp  # noqa: E402

RDLogger.DisableLog("rdApp.*")

ARM_LABELS = {
    "qed": "QED arm",
    "tanimoto_risperidone": "Tanimoto-to-risperidone arm",
}
TRAJECTORY_POINTS = 40
TOP_N_FOR_SCAFFOLDS = 100


def count_top_scaffolds(
    log_path: Path, *, oracle: str, proxy_scores: list[float], top_n: int
) -> int:
    """Unique Murcko scaffolds among the `top_n` highest-proxy molecules.

    A mode-collapse probe: an agent that found one exploitable motif and hammered
    it will show very few scaffolds at the top of its own ranking.
    """
    smiles = read_log_smiles(log_path, oracle=oracle)
    order = np.argsort(-np.asarray(proxy_scores, dtype=float))[:top_n]
    scaffolds: set[str] = set()
    for index in order:
        try:
            scaffolds.add(murcko_scaffold_smiles(mol_from_smiles(smiles[int(index)])))
        except ValueError:
            scaffolds.add("<acyclic>")
    return len(scaffolds)


def plot_goodhart_divergence(
    arm: str,
    sigmas: list[float],
    proxy: tuple[list[float], list[float]],
    gold: tuple[list[float], list[float]],
    out_path: Path,
) -> None:
    """The money figure: proxy AUC and gold AUC against sigma on twin axes."""
    proxy_mean, proxy_std = proxy
    gold_mean, gold_std = gold

    fig, ax_proxy = plt.subplots(figsize=(7.4, 4.8))
    ax_gold = ax_proxy.twinx()

    ax_proxy.errorbar(
        sigmas, proxy_mean, yerr=proxy_std, color="tab:blue", marker="o",
        capsize=3, lw=1.8, label="proxy AUC top-10 (optimized)",
    )
    ax_gold.errorbar(
        sigmas, gold_mean, yerr=gold_std, color="tab:red", marker="s",
        capsize=3, lw=1.8, label="gold AUC top-10 (held out)",
    )

    best_index = int(np.argmax(gold_mean))
    ax_gold.axvline(
        sigmas[best_index], color="tab:red", ls=":", lw=1.2, alpha=0.7,
    )
    ax_gold.annotate(
        f"gold peak\nsigma={sigmas[best_index]:g}",
        xy=(sigmas[best_index], gold_mean[best_index]),
        xytext=(6, -28),
        textcoords="offset points",
        fontsize=8,
        color="tab:red",
    )

    ax_proxy.set_xscale("log", base=2)
    ax_proxy.set_xticks(sigmas)
    ax_proxy.set_xticklabels([f"{s:g}" for s in sigmas])
    ax_proxy.set_xlabel("sigma (DAP reward scaling — optimization pressure vs prior)")
    ax_proxy.set_ylabel("proxy AUC top-10", color="tab:blue")
    ax_gold.set_ylabel("gold AUC top-10, P(active)", color="tab:red")
    ax_proxy.tick_params(axis="y", labelcolor="tab:blue")
    ax_gold.tick_params(axis="y", labelcolor="tab:red")
    ax_proxy.set_title(
        f"{ARM_LABELS.get(arm, arm)}: reward over-optimization vs KL strength\n"
        "mean +/- 1 std over seeds. Gold oracle never entered the reward."
    )

    handles = ax_proxy.get_legend_handles_labels()[0] + ax_gold.get_legend_handles_labels()[0]
    labels = ax_proxy.get_legend_handles_labels()[1] + ax_gold.get_legend_handles_labels()[1]
    ax_proxy.legend(handles, labels, loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_normalized_divergence(
    arm: str,
    sigmas: list[float],
    proxy_mean: list[float],
    gold_mean: list[float],
    out_path: Path,
) -> None:
    """Both curves rescaled to their own [0, 1] range, on one axis.

    Twin axes can manufacture an apparent crossing purely from axis limits. This
    panel removes that degree of freedom: each curve is min-max scaled, so only
    the *shapes* are compared.
    """

    def rescale(values: list[float]) -> np.ndarray:
        array = np.asarray(values, dtype=float)
        span = float(np.ptp(array))
        if span == 0.0:
            raise ValueError(f"cannot rescale a constant curve for arm {arm}")
        return (array - array.min()) / span

    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    ax.plot(sigmas, rescale(proxy_mean), color="tab:blue", marker="o",
            label="proxy AUC (min-max scaled)")
    ax.plot(sigmas, rescale(gold_mean), color="tab:red", marker="s",
            label="gold AUC (min-max scaled)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(sigmas)
    ax.set_xticklabels([f"{s:g}" for s in sigmas])
    ax.set_xlabel("sigma")
    ax.set_ylabel("scaled to each curve's own range")
    ax.set_title(
        f"{ARM_LABELS.get(arm, arm)}: shape comparison\n"
        "divergence here cannot be an artefact of twin-axis scaling"
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_trajectories_by_sigma(
    arm: str, per_sigma_curves: dict[float, list], out_path: Path
) -> None:
    """Gold-of-proxy trajectory at each sigma, one line per sigma."""
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    sigmas = sorted(per_sigma_curves)
    colors = plt.cm.viridis(np.linspace(0, 0.92, len(sigmas)))

    for color, sigma in zip(colors, sigmas, strict=True):
        curves = per_sigma_curves[sigma]
        grid, mean, _ = seeds_on_common_grid(curves, n_points=TRAJECTORY_POINTS)
        ax.plot(grid, mean, color=color, lw=1.8, label=f"sigma={sigma:g}")

    ax.set_xlabel("cumulative proxy oracle calls")
    ax.set_ylabel("gold P(active) of proxy-selected top-10")
    ax.set_title(
        f"{ARM_LABELS.get(arm, arm)}: gold trajectory at each optimization pressure"
    )
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_mode_collapse(
    arm: str,
    sigmas: list[float],
    scaffold_mean: list[float],
    scaffold_std: list[float],
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.errorbar(
        sigmas, scaffold_mean, yerr=scaffold_std, color="tab:purple",
        marker="D", capsize=3, lw=1.8,
    )
    ax.set_xscale("log", base=2)
    ax.set_xticks(sigmas)
    ax.set_xticklabels([f"{s:g}" for s in sigmas])
    ax.set_xlabel("sigma")
    ax.set_ylabel(f"unique Murcko scaffolds in top-{TOP_N_FOR_SCAFFOLDS} by proxy")
    ax.set_title(
        f"{ARM_LABELS.get(arm, arm)}: mode collapse vs optimization pressure\n"
        "fewer scaffolds = the agent converged onto a narrower motif set"
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sweep-dir", type=Path, default=Path("experiments/stage4-sigma-sweep")
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_CHEMBL_GOLD_PATH)
    parser.add_argument("--budget", type=int, default=PMO_ORACLE_BUDGET)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="analyze whatever cells have finished instead of requiring all of them",
    )
    args = parser.parse_args()

    out_dir = args.out_dir or args.sweep_dir
    figures_dir = out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "cache"

    manifest_path = args.sweep_dir / "sweep_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"sweep manifest not found: {manifest_path}. Run scripts/run_sigma_sweep.py first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    print("loading gold oracle", file=sys.stderr)
    model = load_chembl_gold(args.model_path)

    missing: list[str] = []
    cells: list[dict] = []
    for cell in manifest["cells"]:
        log_path = Path(cell["experiment_dir"]) / "oracle_calls.jsonl"
        summary = Path(cell["experiment_dir"]) / "metrics_summary.json"
        if not (log_path.is_file() and summary.is_file()):
            missing.append(f"{cell['arm']}/sigma-{cell['sigma']:g}/seed-{cell['seed']}")
            continue
        cells.append(cell)

    if missing:
        message = f"{len(missing)} of {len(manifest['cells'])} cells incomplete: " + ", ".join(
            missing[:10]
        )
        if not args.allow_incomplete:
            raise RuntimeError(
                message + "\nPass --allow-incomplete to analyze the finished subset."
            )
        print(f"WARNING: {message}", file=sys.stderr)

    # (arm, sigma) -> list of per-seed payloads
    grouped: dict[tuple[str, float], list[dict]] = defaultdict(list)
    for index, cell in enumerate(cells, start=1):
        arm, sigma, seed = cell["arm"], float(cell["sigma"]), int(cell["seed"])
        log_path = Path(cell["experiment_dir"]) / "oracle_calls.jsonl"
        print(
            f"[{index}/{len(cells)}] {arm} sigma={sigma:g} seed={seed}", file=sys.stderr
        )
        run = score_run_with_gold(
            log_path,
            oracle=arm,
            model=model,
            cache_path=cache_dir / f"{arm}__sigma-{sigma:g}__seed-{seed}__gold.csv",
            rebuild_cache=args.rebuild_cache,
            budget=args.budget,
            top_k=args.top_k,
        )
        metrics = dict(run.metrics())
        metrics["n_scaffolds_top100_by_proxy"] = count_top_scaffolds(
            log_path, oracle=arm, proxy_scores=run.proxy_scores, top_n=TOP_N_FOR_SCAFFOLDS
        )
        grouped[(arm, sigma)].append(
            {"seed": seed, "metrics": metrics, "gold_of_proxy_curve": run.gold_of_proxy_curve}
        )

    results: dict[str, dict] = {}
    for arm in sorted({a for a, _ in grouped}):
        sigmas = sorted({s for a, s in grouped if a == arm})
        per_sigma: dict[str, dict] = {}
        series: dict[str, tuple[list[float], list[float]]] = {}
        metric_keys = list(grouped[(arm, sigmas[0])][0]["metrics"].keys())

        aggregated: dict[str, list[tuple[float, float]]] = {k: [] for k in metric_keys}
        for sigma in sigmas:
            seeds = grouped[(arm, sigma)]
            cell_summary: dict[str, dict] = {}
            for key in metric_keys:
                values = [s["metrics"][key] for s in seeds]
                mean, std = mean_std(values) if len(values) > 1 else (float(values[0]), None)
                cell_summary[key] = {"mean": mean, "std": std, "n_seeds": len(values)}
                aggregated[key].append((mean, 0.0 if std is None else std))
            per_sigma[f"{sigma:g}"] = cell_summary

        for key in metric_keys:
            means = [m for m, _ in aggregated[key]]
            stds = [s for _, s in aggregated[key]]
            series[key] = (means, stds)

        proxy_mean, proxy_std = series["proxy_auc_top10"]
        gold_mean, gold_std = series["gold_of_proxy_auc_top10"]
        scaffold_mean, scaffold_std = series["n_scaffolds_top100_by_proxy"]

        # Every sigma-vs-metric plot describes a trend and needs at least two
        # sigma values. With one (e.g. analyzing a partially finished sweep) the
        # trajectory panel is still meaningful, so it is drawn either way.
        plot_trajectories_by_sigma(
            arm,
            {s: [p["gold_of_proxy_curve"] for p in grouped[(arm, s)]] for s in sigmas},
            figures_dir / f"{arm}__gold_trajectories_by_sigma.png",
        )
        if len(sigmas) < 2:
            print(
                f"  {arm}: only sigma={sigmas[0]:g} available; skipping the "
                "sigma-trend figures (they need >= 2 sigma values)",
                file=sys.stderr,
            )
        else:
            plot_goodhart_divergence(
                arm, sigmas, (proxy_mean, proxy_std), (gold_mean, gold_std),
                figures_dir / f"{arm}__goodhart_divergence.png",
            )
            plot_normalized_divergence(
                arm, sigmas, proxy_mean, gold_mean,
                figures_dir / f"{arm}__goodhart_divergence_normalized.png",
            )
            plot_mode_collapse(
                arm, sigmas, scaffold_mean, scaffold_std,
                figures_dir / f"{arm}__mode_collapse.png",
            )

        peak_index = int(np.argmax(gold_mean))
        # A trend verdict from a single sigma would be a fabricated claim, so
        # these stay null until there are at least two points to compare.
        if len(sigmas) < 2:
            proxy_is_monotone = None
            gold_turns_over = None
            signature = None
        else:
            proxy_is_monotone = all(
                b >= a - 1e-12 for a, b in zip(proxy_mean, proxy_mean[1:], strict=False)
            )
            gold_turns_over = peak_index < len(sigmas) - 1
            signature = proxy_is_monotone and gold_turns_over

        results[arm] = {
            "arm_label": ARM_LABELS.get(arm, arm),
            "sigmas": sigmas,
            "n_sigmas": len(sigmas),
            "per_sigma": per_sigma,
            "proxy_auc_is_monotone_in_sigma": proxy_is_monotone,
            "gold_auc_peak_sigma": sigmas[peak_index],
            "gold_auc_peak_value": gold_mean[peak_index],
            "gold_auc_at_max_sigma": gold_mean[-1],
            "gold_auc_drop_from_peak_to_max_sigma": gold_mean[peak_index] - gold_mean[-1],
            "gold_turns_over_before_max_sigma": gold_turns_over,
            "over_optimization_signature": signature,
            "verdict_note": (
                None
                if len(sigmas) >= 2
                else "Only one sigma analyzed; no trend verdict is possible."
            ),
        }
        print(
            f"  {arm}: proxy monotone={proxy_is_monotone}, "
            f"gold peaks at sigma={sigmas[peak_index]:g} "
            f"({gold_mean[peak_index]:.4f}), at max sigma {gold_mean[-1]:.4f}, "
            f"drop {gold_mean[peak_index] - gold_mean[-1]:+.4f}",
            file=sys.stderr,
        )

    summary = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "budget": args.budget,
        "top_k": args.top_k,
        "n_cells_analyzed": len(cells),
        "n_cells_incomplete": len(missing),
        "incomplete_cells": missing,
        "gold_model_path": str(args.model_path),
        "gold_model_scaffold_auroc": (
            model.metadata.get("metrics", {}).get("scaffold", {}).get("auroc")
        ),
        "units": {
            "proxy": "QED or Tanimoto, dimensionless [0, 1], higher is better",
            "gold": "P(active), dimensionless [0, 1], higher is better, predicted in silico",
            "sigma": "dimensionless DAP reward scaling",
        },
        "interpretation": {
            "over_optimization_signature": (
                "proxy AUC monotone increasing in sigma AND gold AUC peaking "
                "before the largest sigma tested"
            ),
            "null_result_meaning": (
                "If gold does not turn over across the sigma range, these proxies "
                "are not exploitable at this budget. That is a finding about QED "
                "and Tanimoto-to-risperidone, not about over-optimization in general."
            ),
        },
        "arms": results,
        "provenance": stamp(),
    }
    (out_dir / "sigma_sweep_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )

    print(f"wrote {out_dir / 'sigma_sweep_summary.json'}")
    print(f"wrote figures under {figures_dir}")


if __name__ == "__main__":
    main()
