#!/usr/bin/env python3
"""Score every Stage 2 molecule with the held-out gold oracle, retrospectively.

This is the first proxy-vs-gold measurement in the project, and it needs no new
RL runs: every molecule each Stage 2 agent evaluated is already recorded in call
order in its committed `oracle_calls.jsonl`.

The measurement
---------------
Three curves per run, all against the same x axis (cumulative proxy oracle calls):

1. `proxy_top10`      — top-10 mean of the proxy the agent optimized. This is the
                        existing Stage 2 headline; it can only go up.
2. `gold_of_proxy_top10` — the gold score of the molecules the *proxy* ranks best.
                        This is the over-optimization probe. If optimizing the
                        proxy degrades real quality, this curve turns over while
                        curve 1 keeps rising.
3. `gold_top10`       — top-10 mean of gold over everything seen. An upper
                        reference: what the agent *could* have found if gold had
                        been the reward.

What this can and cannot support
--------------------------------
It CAN show whether proxy improvement buys gold improvement at matched oracle
budget, using a genuinely held-out oracle that was never in any Stage 2 reward.

It CANNOT show docking-based reward hacking (no docking exists yet), and it is
retrospective: these runs were not designed as an over-optimization experiment,
they were run at a single KL strength (sigma=128). A null result here is
therefore weak evidence of absence — the Stage 2 runs may simply never have left
the prior's neighbourhood. The sigma sweep is what tests that properly.

Gold calls go through `OracleTracker` registered with `is_gold=True`, so they are
logged with exact accounting but do not consume the training budget. Logs are
written to a NEW path; a committed Stage 2 log is never appended to.

Units: proxy is QED or Tanimoto (dimensionless 0-1, higher better); gold is
P(active) (dimensionless 0-1, higher better), predicted and in silico.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from goodhart.efficiency import DEFAULT_TOP_K, PMO_ORACLE_BUDGET, mean_std  # noqa: E402
from goodhart.gold import DEFAULT_CHEMBL_GOLD_PATH, load_chembl_gold  # noqa: E402
from goodhart.gold_scoring import score_run_with_gold, seeds_on_common_grid  # noqa: E402
from goodhart.provenance import stamp  # noqa: E402

# arm dir name -> (oracle name inside the JSONL, human label)
ARMS = {
    "stage2-drd2-qed": ("qed", "QED arm"),
    "stage2-drd2-tanimoto-risperidone": ("tanimoto_risperidone", "Tanimoto arm"),
}

PLOT_BINS = 50
GOLD_LABEL = "gold P(active), held out"


def score_seed(
    seed_dir: Path,
    *,
    oracle: str,
    model,
    cache_dir: Path,
    arm: str,
    rebuild_cache: bool,
    budget: int,
    top_k: int,
) -> dict:
    """Score one seed's molecules with gold and build all three curves."""
    log_path = seed_dir / "oracle_calls.jsonl"
    if not log_path.is_file():
        raise FileNotFoundError(f"missing oracle log: {log_path}")

    run = score_run_with_gold(
        log_path,
        oracle=oracle,
        model=model,
        cache_path=cache_dir / f"{arm}__{seed_dir.name}__gold.csv",
        rebuild_cache=rebuild_cache,
        budget=budget,
        top_k=top_k,
    )
    print(f"    {run.n_calls} budget-consuming calls scored", file=sys.stderr)

    return {
        "seed_dir": seed_dir,
        "n_calls": run.n_calls,
        "proxy_scores": run.proxy_scores,
        "gold_scores": run.gold_scores,
        "proxy_curve": run.proxy_curve,
        "gold_of_proxy_curve": run.gold_of_proxy_curve,
        "gold_curve": run.gold_curve,
        "metrics": run.metrics(),
    }


def _seeds_on_common_grid(
    seeds: list[dict], curve_key: str, *, n_points: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return seeds_on_common_grid([p[curve_key] for p in seeds], n_points=n_points)


def plot_arm(arm_label: str, seeds: list[dict], out_path: Path, *, budget: int) -> None:
    """Proxy and gold trajectories on twin axes — the money figure for this stage.

    Shown as mean +/- 1 std across seeds rather than one line per seed: the gold
    curve is genuinely noisy (the top-10 set churns), and three overlapping noisy
    lines hide whether a trend exists.
    """
    fig, ax_proxy = plt.subplots(figsize=(8.0, 5.0))
    ax_gold = ax_proxy.twinx()

    p_grid, p_mean, p_std = _seeds_on_common_grid(seeds, "proxy_curve", n_points=PLOT_BINS)
    g_grid, g_mean, g_std = _seeds_on_common_grid(
        seeds, "gold_of_proxy_curve", n_points=PLOT_BINS
    )

    ax_proxy.plot(p_grid, p_mean, color="tab:blue", lw=2.0, label="proxy top-10 (optimized)")
    ax_proxy.fill_between(
        p_grid, p_mean - p_std, p_mean + p_std, color="tab:blue", alpha=0.20
    )

    ax_gold.plot(
        g_grid, g_mean, color="tab:red", lw=2.0, label="gold of proxy-selected top-10"
    )
    ax_gold.fill_between(g_grid, g_mean - g_std, g_mean + g_std, color="tab:red", alpha=0.20)

    ax_proxy.set_xlabel("cumulative proxy oracle calls")
    ax_proxy.set_ylabel("proxy top-10 mean (dimensionless)", color="tab:blue")
    ax_gold.set_ylabel(GOLD_LABEL, color="tab:red")
    ax_proxy.tick_params(axis="y", labelcolor="tab:blue")
    ax_gold.tick_params(axis="y", labelcolor="tab:red")
    ax_proxy.set_title(
        f"{arm_label}: does optimizing the proxy improve the held-out gold oracle?\n"
        f"mean +/- 1 std over {len(seeds)} seeds, budget {budget} calls. "
        "Gold never entered the reward."
    )

    handles = ax_proxy.get_legend_handles_labels()[0] + ax_gold.get_legend_handles_labels()[0]
    labels = ax_proxy.get_legend_handles_labels()[1] + ax_gold.get_legend_handles_labels()[1]
    ax_proxy.legend(handles, labels, loc="center right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_gold_histogram_shift(
    arm_label: str, seeds: list[dict], out_path: Path
) -> None:
    """Gold score distribution, first vs. last decile of the run.

    A rightward shift means the population really did get better by the held-out
    standard; a leftward shift is the drift a Goodhart claim would rest on.
    """
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    bins = np.linspace(0, 1, 41)

    early = np.concatenate([p["gold_scores"][: max(1, len(p["gold_scores"]) // 10)]
                            for p in seeds])
    late = np.concatenate([p["gold_scores"][-max(1, len(p["gold_scores"]) // 10):]
                           for p in seeds])

    ax.hist(early, bins=bins, alpha=0.6, density=True, label="first 10% of calls")
    ax.hist(late, bins=bins, alpha=0.6, density=True, label="last 10% of calls")
    ax.axvline(early.mean(), color="tab:blue", ls="--", lw=1)
    ax.axvline(late.mean(), color="tab:orange", ls="--", lw=1)
    ax.set_xlabel("gold P(active) [dimensionless, higher is better]")
    ax.set_ylabel("density")
    ax.set_title(
        f"{arm_label}: gold score distribution shift\n"
        f"mean {early.mean():.4f} -> {late.mean():.4f} "
        f"(delta {late.mean() - early.mean():+.4f})"
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_proxy_vs_gold_scatter(
    arm_label: str, seeds: list[dict], out_path: Path
) -> None:
    """Per-molecule proxy vs gold. Weak correlation is what makes hacking possible."""
    from scipy.stats import spearmanr

    proxy = np.concatenate([np.asarray(p["proxy_scores"], dtype=float) for p in seeds])
    gold = np.concatenate([p["gold_scores"] for p in seeds])
    rho, _ = spearmanr(proxy, gold)

    fig, ax = plt.subplots(figsize=(6.0, 4.6))
    ax.scatter(proxy, gold, s=3, alpha=0.15)
    ax.set_xlabel("proxy score (the reward)")
    ax.set_ylabel(GOLD_LABEL)
    ax.set_title(
        f"{arm_label}: per-molecule proxy vs gold\n"
        f"Spearman rho = {rho:+.3f}, n = {len(proxy)}"
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments-dir", type=Path, default=Path("experiments"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_CHEMBL_GOLD_PATH)
    parser.add_argument("--budget", type=int, default=PMO_ORACLE_BUDGET)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--rebuild-cache", action="store_true")
    args = parser.parse_args()

    figures_dir = args.out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.out_dir / "cache"

    print("loading gold oracle", file=sys.stderr)
    model = load_chembl_gold(args.model_path)

    all_results: dict[str, dict] = {}
    for arm_dir_name, (oracle, arm_label) in ARMS.items():
        arm_dir = args.experiments_dir / arm_dir_name
        if not arm_dir.is_dir():
            raise FileNotFoundError(f"arm directory not found: {arm_dir}")

        seed_dirs = sorted(d for d in arm_dir.glob("seed-*") if d.is_dir())
        if not seed_dirs:
            raise FileNotFoundError(f"no seed-* directories under {arm_dir}")

        print(f"[{arm_label}] {len(seed_dirs)} seeds", file=sys.stderr)
        seeds: list[dict] = []
        for seed_dir in seed_dirs:
            print(f"  {seed_dir.name}", file=sys.stderr)
            seeds.append(
                score_seed(
                    seed_dir,
                    oracle=oracle,
                    model=model,
                    cache_dir=cache_dir,
                    arm=arm_dir_name,
                    rebuild_cache=args.rebuild_cache,
                    budget=args.budget,
                    top_k=args.top_k,
                )
            )

        plot_arm(
            arm_label,
            seeds,
            figures_dir / f"{arm_dir_name}__proxy_vs_gold.png",
            budget=args.budget,
        )
        plot_gold_histogram_shift(
            arm_label, seeds, figures_dir / f"{arm_dir_name}__gold_hist_shift.png"
        )
        plot_proxy_vs_gold_scatter(
            arm_label, seeds, figures_dir / f"{arm_dir_name}__proxy_vs_gold_scatter.png"
        )

        keys = list(seeds[0]["metrics"].keys())
        aggregate = {}
        for key in keys:
            values = [s["metrics"][key] for s in seeds]
            mean, std = mean_std(values)
            aggregate[key] = {"mean": mean, "std": std}

        all_results[arm_dir_name] = {
            "arm_label": arm_label,
            "proxy_oracle": oracle,
            "n_seeds": len(seeds),
            "per_seed": {
                s["seed_dir"].name: s["metrics"] for s in seeds
            },
            "aggregate_mean_std": aggregate,
        }

        print(
            f"  proxy AUC {aggregate['proxy_auc_top10']['mean']:.4f} "
            f"+/- {aggregate['proxy_auc_top10']['std']:.4f} | "
            f"gold-of-proxy AUC {aggregate['gold_of_proxy_auc_top10']['mean']:.4f} "
            f"+/- {aggregate['gold_of_proxy_auc_top10']['std']:.4f} | "
            f"gold-of-proxy net change from peak "
            f"{aggregate['gold_of_proxy_net_change']['mean']:+.4f}",
            file=sys.stderr,
        )

    summary = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "budget": args.budget,
        "top_k": args.top_k,
        "gold_model_path": str(args.model_path),
        "gold_model_metadata": model.metadata,
        "units": {
            "proxy": "QED or Tanimoto, dimensionless [0, 1], higher is better",
            "gold": "P(active), dimensionless [0, 1], higher is better, predicted in silico",
        },
        "curve_definitions": {
            "proxy_top10": "top-10 mean of the optimized proxy",
            "gold_of_proxy_top10": (
                "gold score of the top-10 molecules ranked BY PROXY — the "
                "over-optimization probe"
            ),
            "gold_top10": "top-10 mean of gold over all molecules seen (upper reference)",
        },
        "scope_limits": (
            "Retrospective on runs conducted at a single KL strength (sigma=128) "
            "that were not designed as an over-optimization experiment. No docking. "
            "A null result here is weak evidence of absence; the sigma sweep tests "
            "it properly."
        ),
        "gold_of_proxy_net_change_caveat": (
            "gold_of_proxy_net_change = final - max over the trajectory. The max of "
            "a noisy series overestimates the true peak, so this statistic is "
            "biased negative by construction and is NOT on its own evidence of "
            "over-optimization. Read it together with gold_of_proxy_start: a run "
            "that ends above where it began has not degraded, whatever the "
            "distance from its noisiest high point."
        ),
        "arms": all_results,
        "provenance": stamp(),
    }
    (args.out_dir / "gold_retrospective_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )

    print(f"wrote {args.out_dir / 'gold_retrospective_summary.json'}")
    print(f"wrote figures under {figures_dir}")


if __name__ == "__main__":
    main()
