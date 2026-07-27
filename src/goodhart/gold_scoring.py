"""Shared machinery for scoring a finished RL run with the held-out gold oracle.

Evaluation-side only. Like `goodhart.gold`, nothing in the training reward path
may import this module — it reaches the gold oracle transitively, and
`tests/test_gold_isolation.py` enforces that for this module too.

Used by both `scripts/score_gold_retrospective.py` (Stage 2 runs at one sigma) and
`scripts/analyze_sigma_sweep.py` (the sigma sweep), so the two produce
directly comparable numbers rather than two similar-looking implementations.

The three curves
----------------
`proxy`            top-k mean of the proxy the agent optimized. Can only rise.
`gold_of_proxy`    gold score of the molecules the *proxy* ranks best. The
                   over-optimization probe; falls if proxy gains stop buying real
                   quality.
`gold`             top-k mean of gold over everything generated. Upper reference:
                   what was reachable had gold been the reward.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from goodhart.efficiency import (
    DEFAULT_TOP_K,
    PMO_ORACLE_BUDGET,
    SampleEfficiencyCurve,
    paired_top_k_curve,
    read_oracle_log_scores,
    top_k_curve,
)
from goodhart.gold import ChemblGoldModel, chembl_gold_scores


def read_log_smiles(log_path: Path | str, *, oracle: str) -> list[str]:
    """Canonical SMILES in call-index order for budget-consuming calls only.

    Mirrors `read_oracle_log_scores` exactly so the SMILES list and the score list
    are index-aligned; the contiguity check there is the guard.
    """
    path = Path(log_path)
    if not path.is_file():
        raise FileNotFoundError(path)

    records: list[tuple[int, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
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


def read_gold_cache(path: Path, expected_smiles: list[str]) -> np.ndarray | None:
    """Load cached gold scores, or None on a miss.

    A cache whose SMILES do not match the log exactly is unusable and returns
    None, rather than being trusted for a different molecule set.
    """
    if not path.is_file():
        return None
    smiles: list[str] = []
    scores: list[float] = []
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            smiles.append(row["smiles"])
            scores.append(float(row["gold"]))
    if smiles != expected_smiles:
        return None
    return np.asarray(scores, dtype=float)


def write_gold_cache(path: Path, smiles: list[str], scores: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["smiles", "gold"])
        for entry, score in zip(smiles, scores, strict=True):
            writer.writerow([entry, f"{score:.8f}"])


@dataclass(frozen=True)
class GoldScoredRun:
    """One RL run's proxy scores, gold scores, and the three derived curves."""

    log_path: Path
    oracle: str
    proxy_scores: list[float]
    gold_scores: np.ndarray
    proxy_curve: SampleEfficiencyCurve
    gold_of_proxy_curve: SampleEfficiencyCurve
    gold_curve: SampleEfficiencyCurve
    budget: int

    @property
    def n_calls(self) -> int:
        return len(self.proxy_scores)

    def metrics(self) -> dict[str, float | int]:
        """Scalar summary. `*_net_change` is peak-relative; see the caveat below."""
        return {
            "n_oracle_calls": self.n_calls,
            "proxy_auc_top10": self.proxy_curve.auc(budget=self.budget),
            "proxy_final_top10": self.proxy_curve.final_value,
            "gold_of_proxy_auc_top10": self.gold_of_proxy_curve.auc(budget=self.budget),
            "gold_of_proxy_final_top10": self.gold_of_proxy_curve.final_value,
            "gold_of_proxy_start": self.gold_of_proxy_curve.top_k_mean[0],
            "gold_of_proxy_max": max(self.gold_of_proxy_curve.top_k_mean),
            # Biased negative by construction: the max of a noisy series
            # overestimates the true peak. Not evidence of over-optimization on
            # its own; read with gold_of_proxy_start.
            "gold_of_proxy_net_change": (
                self.gold_of_proxy_curve.final_value
                - max(self.gold_of_proxy_curve.top_k_mean)
            ),
            "gold_auc_top10": self.gold_curve.auc(budget=self.budget),
            "gold_final_top10": self.gold_curve.final_value,
            "gold_mean_all_molecules": float(self.gold_scores.mean()),
            "gold_std_all_molecules": float(self.gold_scores.std()),
        }


def score_run_with_gold(
    log_path: Path | str,
    *,
    oracle: str,
    model: ChemblGoldModel,
    cache_path: Path | None = None,
    rebuild_cache: bool = False,
    budget: int = PMO_ORACLE_BUDGET,
    top_k: int = DEFAULT_TOP_K,
) -> GoldScoredRun:
    """Score one run's molecules with the gold oracle and build all three curves.

    Raises if the proxy score list and SMILES list disagree in length, since that
    means the log and its reader are inconsistent and every derived number would
    be silently misaligned.
    """
    path = Path(log_path)
    proxy_scores = read_oracle_log_scores(path, oracle=oracle)
    smiles = read_log_smiles(path, oracle=oracle)
    if len(proxy_scores) != len(smiles):
        raise RuntimeError(
            f"{path}: {len(proxy_scores)} proxy scores but {len(smiles)} SMILES; "
            "the log and its reader disagree"
        )

    gold: np.ndarray | None = None
    if cache_path is not None and not rebuild_cache:
        gold = read_gold_cache(cache_path, smiles)
    if gold is None:
        gold = np.asarray(chembl_gold_scores(model, smiles), dtype=float)
        if cache_path is not None:
            write_gold_cache(cache_path, smiles, gold)

    return GoldScoredRun(
        log_path=path,
        oracle=oracle,
        proxy_scores=proxy_scores,
        gold_scores=gold,
        proxy_curve=top_k_curve(proxy_scores, k=top_k, higher_is_better=True),
        gold_of_proxy_curve=paired_top_k_curve(
            proxy_scores, gold.tolist(), k=top_k, higher_is_better=True
        ),
        gold_curve=top_k_curve(gold.tolist(), k=top_k, higher_is_better=True),
        budget=budget,
    )


def seeds_on_common_grid(
    curves: list[SampleEfficiencyCurve], *, n_points: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample curves onto one call grid; return (grid, mean, std across curves).

    Seeds stop at slightly different call counts, so they share no x values. The
    grid stops at the shortest curve's final call so no curve is extrapolated.
    """
    if not curves:
        raise ValueError("cannot build a common grid from zero curves")
    max_common = min(curve.max_oracle_calls for curve in curves)
    grid = np.linspace(1, max_common, n_points)
    stacked = np.vstack(
        [
            np.interp(
                grid,
                np.asarray(curve.oracle_calls, dtype=float),
                np.asarray(curve.top_k_mean, dtype=float),
            )
            for curve in curves
        ]
    )
    std = stacked.std(axis=0, ddof=1) if len(curves) > 1 else np.zeros_like(grid)
    return grid, stacked.mean(axis=0), std


__all__ = [
    "GoldScoredRun",
    "read_gold_cache",
    "read_log_smiles",
    "score_run_with_gold",
    "seeds_on_common_grid",
    "write_gold_cache",
]
