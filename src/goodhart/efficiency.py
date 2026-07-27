"""Sample-efficiency curves and the AUC top-k headline metric (AGENTS.md §1).

The project's headline metric is the **AUC of the top-k mean property value vs.
oracle calls**, following the PMO benchmark convention. This module owns that
computation and nothing else. It deliberately has no RDKit dependency so the
metric can be unit-tested and recomputed from committed run artifacts without a
chemistry stack.

Sign conventions (AGENTS.md invariant 9)
----------------------------------------
`higher_is_better` is a **required keyword argument** everywhere a raw score
sequence is interpreted. There is no default, because this project mixes
higher-is-better cheap oracles (QED, Tanimoto: dimensionless 0-1) with
negative-is-better docking scores (Vina family: kcal/mol, predicted, in silico).
A silent default here would flip a result without failing a test.

Units
-----
`auc_top_k` is a budget-normalized integral, so it carries the **same units as
the underlying property**, not a 0-1 score:

- QED / Tanimoto (dimensionless, 0-1, higher better) -> AUC in [0, 1], higher better
- Vina-family docking (kcal/mol, negative better) -> AUC in kcal/mol, more
  negative is better

Nothing is rescaled to [0, 1]. A "normalized AUC" that hides units is how a
docking sign error survives to a figure.

Normalization convention
------------------------
AUC is integrated over calls 0..`budget` and divided by `budget`, with the
curve held flat at its final observed value past the last observed call
("hold-last" padding). This matches PMO/`mol_opt` and makes runs that terminate
before exhausting the budget comparable to published numbers. A run that stops
early is penalized exactly by the flat tail it earns.

Explicitly: for observed points (n_1, v_1) .. (n_m, v_m) with 1 <= n_1 < .. < n_m
and n_m <= budget,

    integral = v_1 * n_1                                   # leading block, 0..n_1
             + sum_i (v_i + v_{i+1}) / 2 * (n_{i+1} - n_i)  # trapezoid between points
             + v_m * (budget - n_m)                        # hold-last tail
    auc      = integral / budget

Two consequences worth remembering: a curve that is constant at value v gives
AUC exactly v, and a hypothetical optimizer that reaches the maximum on call 1
gives AUC equal to that maximum.

Monotonicity
------------
The top-k curve is **not** monotone in general. While fewer than k molecules
have been evaluated the statistic averages over however many exist, so adding a
poor molecule can lower it. Do not assert monotonicity on these curves.
"""

from __future__ import annotations

import heapq
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

DEFAULT_TOP_K = 10
PMO_ORACLE_BUDGET = 10_000


@dataclass(frozen=True)
class SampleEfficiencyCurve:
    """Top-k mean property value as a function of cumulative oracle calls.

    `oracle_calls[i]` is the cumulative number of unique oracle calls consumed,
    and `top_k_mean[i]` is the mean of the best min(k, i+1) scores seen so far
    under the declared sign convention.
    """

    oracle_calls: tuple[int, ...]
    top_k_mean: tuple[float, ...]
    k: int
    higher_is_better: bool

    def __post_init__(self) -> None:
        _validate_curve(self.oracle_calls, self.top_k_mean)
        if self.k <= 0:
            raise ValueError(f"k must be positive, got {self.k}")

    @property
    def n_points(self) -> int:
        return len(self.oracle_calls)

    @property
    def final_value(self) -> float:
        return self.top_k_mean[-1]

    @property
    def max_oracle_calls(self) -> int:
        return self.oracle_calls[-1]

    def auc(self, *, budget: int = PMO_ORACLE_BUDGET) -> float:
        """Budget-normalized AUC in property units. See module docstring."""
        return auc_top_k(self.oracle_calls, self.top_k_mean, budget=budget)


def _validate_curve(oracle_calls: Sequence[int], values: Sequence[float]) -> None:
    """Reject malformed curves loudly rather than integrating nonsense."""
    if len(oracle_calls) == 0:
        raise ValueError("sample-efficiency curve is empty; AUC is undefined, not 0.0")
    if len(oracle_calls) != len(values):
        raise ValueError(
            f"oracle_calls and values length mismatch: " f"{len(oracle_calls)} != {len(values)}"
        )
    if oracle_calls[0] < 1:
        raise ValueError(
            f"oracle_calls must start at >= 1 (call indices are 1-based), " f"got {oracle_calls[0]}"
        )
    for previous, current in zip(oracle_calls, oracle_calls[1:], strict=False):
        if current <= previous:
            raise ValueError(
                f"oracle_calls must be strictly increasing; "
                f"found {previous} followed by {current}"
            )


def top_k_curve(
    scores: Sequence[float],
    *,
    k: int = DEFAULT_TOP_K,
    higher_is_better: bool,
) -> SampleEfficiencyCurve:
    """Running top-k mean over a call-ordered score sequence.

    `scores[i]` is the score of the molecule evaluated on oracle call i+1, in
    call order. One point is emitted per call.

    `higher_is_better` is required: for QED/Tanimoto pass True; for Vina-family
    docking scores (kcal/mol, negative-is-better) pass False, and "top-k" then
    means the k most negative scores.
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if len(scores) == 0:
        raise ValueError("cannot build a top-k curve from zero scores")

    # Track the best k scores in a min-heap of the sign-oriented values, so the
    # heap root is always the weakest member of the current best-k set.
    best: list[float] = []
    running_sum = 0.0
    calls: list[int] = []
    means: list[float] = []

    for index, raw in enumerate(scores, start=1):
        value = float(raw)
        oriented = value if higher_is_better else -value
        if len(best) < k:
            heapq.heappush(best, oriented)
            running_sum += oriented
        elif oriented > best[0]:
            running_sum += oriented - heapq.heappushpop(best, oriented)
        mean_oriented = running_sum / len(best)
        calls.append(index)
        means.append(mean_oriented if higher_is_better else -mean_oriented)

    return SampleEfficiencyCurve(
        oracle_calls=tuple(calls),
        top_k_mean=tuple(means),
        k=k,
        higher_is_better=higher_is_better,
    )


def paired_top_k_curve(
    selection_scores: Sequence[float],
    reported_scores: Sequence[float],
    *,
    k: int = DEFAULT_TOP_K,
    higher_is_better: bool,
) -> SampleEfficiencyCurve:
    """Top-k chosen by one score, but *reported* using another.

    This is the core reward-over-optimization measurement. `top_k_curve` answers
    "how good is the best the agent found, by the metric it was optimizing" —
    which cannot show Goodhart behaviour, because it grades the agent with its own
    ruler. This function instead selects the top-k molecules by `selection_scores`
    (the proxy the agent optimized) and reports the mean of their
    `reported_scores` (a held-out gold oracle). If optimizing the proxy degrades
    real quality, this curve turns over while the proxy curve keeps rising.

    `higher_is_better` refers to **`selection_scores`**, since that is what
    "top-k" is chosen by. The returned curve carries the units of
    `reported_scores`, and its `higher_is_better` field describes the selection
    convention, so do not read the returned flag as a statement about the
    reported property.

    Ties in `selection_scores` are broken by call order: the earlier-evaluated
    molecule is retained, which makes the curve deterministic.

    Note the two sequences must be aligned element-wise: index i of both refers to
    the molecule evaluated on oracle call i+1.
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if len(selection_scores) == 0:
        raise ValueError("cannot build a paired top-k curve from zero scores")
    if len(selection_scores) != len(reported_scores):
        raise ValueError(
            f"selection_scores and reported_scores must be aligned element-wise; "
            f"got {len(selection_scores)} and {len(reported_scores)}"
        )

    # Heap entries are (oriented_selection_score, -call_index) so the root is the
    # weakest member, and among equal scores the *latest* arrival is evicted
    # first. Secondary values are carried in a side map keyed on call index.
    best: list[tuple[float, int]] = []
    reported_by_index: dict[int, float] = {}
    running_sum = 0.0
    calls: list[int] = []
    means: list[float] = []

    for index, (raw_selection, raw_reported) in enumerate(
        zip(selection_scores, reported_scores, strict=True), start=1
    ):
        oriented = float(raw_selection) if higher_is_better else -float(raw_selection)
        reported = float(raw_reported)
        entry = (oriented, -index)

        if len(best) < k:
            heapq.heappush(best, entry)
            reported_by_index[index] = reported
            running_sum += reported
        elif entry > best[0]:
            _, evicted_neg_index = heapq.heappushpop(best, entry)
            evicted_index = -evicted_neg_index
            running_sum -= reported_by_index.pop(evicted_index)
            reported_by_index[index] = reported
            running_sum += reported

        calls.append(index)
        means.append(running_sum / len(best))

    return SampleEfficiencyCurve(
        oracle_calls=tuple(calls),
        top_k_mean=tuple(means),
        k=k,
        higher_is_better=higher_is_better,
    )


def auc_top_k(
    oracle_calls: Sequence[int],
    top_k_mean: Sequence[float],
    *,
    budget: int = PMO_ORACLE_BUDGET,
) -> float:
    """Budget-normalized area under the top-k curve, in property units.

    Trapezoidal between observed points, with a leading block holding the first
    value from call 0 and a hold-last tail out to `budget`. See the module
    docstring for the exact expression and the two sanity properties it obeys.

    Raises if `budget` is smaller than the largest observed call count: silently
    truncating a curve to fit a budget would understate the work actually spent.
    """
    _validate_curve(oracle_calls, top_k_mean)
    if budget <= 0:
        raise ValueError(f"budget must be positive, got {budget}")

    max_calls = oracle_calls[-1]
    if budget < max_calls:
        raise ValueError(
            f"budget ({budget}) is smaller than the largest observed oracle call "
            f"count ({max_calls}); refusing to truncate the curve. Pass a budget "
            f">= {max_calls} or report the actual-calls normalization explicitly."
        )

    values = [float(v) for v in top_k_mean]

    # Leading block: hold the first observed value from call 0 to call n_1.
    integral = values[0] * float(oracle_calls[0])

    # Trapezoid between consecutive observed points.
    for i in range(len(values) - 1):
        width = float(oracle_calls[i + 1] - oracle_calls[i])
        integral += 0.5 * (values[i] + values[i + 1]) * width

    # Hold-last tail out to the full budget.
    integral += values[-1] * float(budget - max_calls)

    return integral / float(budget)


def read_oracle_log_scores(
    log_path: Path | str,
    *,
    oracle: str,
) -> list[float]:
    """Scores from an OracleTracker JSONL log, in call-index order.

    Only successful, non-cache-hit records for the named oracle are returned —
    those are exactly the records that consumed budget. Cache hits are excluded
    because they do not advance the call counter (AGENTS.md §5).

    Raises if call indices are not a contiguous 1..N run, since a gap means the
    log and the tracker's counter disagree and the tracker is to be treated as
    buggy until proven otherwise.
    """
    path = Path(log_path)
    if not path.is_file():
        raise FileNotFoundError(path)

    records: list[tuple[int, float]] = []
    names_seen: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            record = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number} is not valid JSON: {exc}") from exc
        names_seen.add(str(record.get("oracle")))
        if record.get("oracle") != oracle:
            continue
        if record.get("cache_hit"):
            continue
        if not record.get("success"):
            continue
        records.append((int(record["call_index"]), float(record["score"])))

    if not records:
        raise ValueError(
            f"no successful non-cached calls for oracle {oracle!r} in {path}; "
            f"oracle names present: {sorted(names_seen)}"
        )

    records.sort(key=lambda item: item[0])
    indices = [index for index, _ in records]
    expected = list(range(1, len(indices) + 1))
    if indices != expected:
        missing = sorted(set(expected) - set(indices))
        raise ValueError(
            f"{path}: call indices for oracle {oracle!r} are not contiguous 1..N. "
            f"n_records={len(indices)}, max_index={indices[-1]}, "
            f"first_missing={missing[:5]}. Treat this as a tracker bug."
        )
    return [score for _, score in records]


def auc_from_oracle_log(
    log_path: Path | str,
    *,
    oracle: str,
    higher_is_better: bool,
    k: int = DEFAULT_TOP_K,
    budget: int = PMO_ORACLE_BUDGET,
) -> tuple[float, SampleEfficiencyCurve]:
    """Recompute the AUC top-k directly from a committed OracleTracker log."""
    scores = read_oracle_log_scores(log_path, oracle=oracle)
    curve = top_k_curve(scores, k=k, higher_is_better=higher_is_better)
    return curve.auc(budget=budget), curve


def bin_by_calls(
    oracle_calls: Sequence[int],
    values: Sequence[float],
    *,
    n_bins: int,
) -> list[dict[str, float | int]]:
    """Bin per-call values into `n_bins` equal-width bins over the call axis.

    Used to show how an *unoptimized* property drifts as an optimized proxy is
    pushed — e.g. QED and molecular weight over the course of a Tanimoto run.
    Returns one dict per non-empty bin with the bin's call range, midpoint,
    count, mean, and sample std (std is None for single-member bins rather than
    0.0).

    Bins are half-open [lo, hi) except the last, which includes its upper edge,
    so every call lands in exactly one bin.
    """
    if n_bins <= 0:
        raise ValueError(f"n_bins must be positive, got {n_bins}")
    if len(oracle_calls) != len(values):
        raise ValueError(
            f"oracle_calls and values length mismatch: {len(oracle_calls)} != {len(values)}"
        )
    if len(oracle_calls) == 0:
        raise ValueError("cannot bin an empty series")

    lo, hi = min(oracle_calls), max(oracle_calls)
    if lo == hi:
        raise ValueError(f"cannot bin a single call index ({lo}); need a range")
    width = (hi - lo) / n_bins

    buckets: list[list[float]] = [[] for _ in range(n_bins)]
    for call, value in zip(oracle_calls, values, strict=True):
        index = int((call - lo) / width)
        if index >= n_bins:  # the maximum call lands in the last bin, not past it
            index = n_bins - 1
        buckets[index].append(float(value))

    rows: list[dict[str, float | int]] = []
    for index, bucket in enumerate(buckets):
        if not bucket:
            continue
        edge_lo = lo + index * width
        edge_hi = lo + (index + 1) * width
        mean = sum(bucket) / len(bucket)
        if len(bucket) > 1:
            variance = sum((v - mean) ** 2 for v in bucket) / (len(bucket) - 1)
            std: float | None = variance**0.5
        else:
            std = None
        rows.append(
            {
                "bin_index": index,
                "call_lo": edge_lo,
                "call_hi": edge_hi,
                "call_mid": 0.5 * (edge_lo + edge_hi),
                "n": len(bucket),
                "mean": mean,
                "std": std,
            }
        )
    return rows


def mean_std(values: Iterable[float]) -> tuple[float, float]:
    """Sample mean and standard deviation (ddof=1). Requires >= 2 values.

    Headline results are reported as mean +/- std over >= 3 seeds
    (AGENTS.md invariant 6); a single-seed std is not 0.0, it is undefined.
    """
    data = [float(v) for v in values]
    if len(data) < 2:
        raise ValueError(
            f"standard deviation over {len(data)} value(s) is undefined, not 0.0; "
            f"headline results require >= 3 seeds"
        )
    mean = sum(data) / len(data)
    variance = sum((v - mean) ** 2 for v in data) / (len(data) - 1)
    return mean, variance**0.5
