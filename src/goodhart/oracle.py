"""OracleTracker — every expensive evaluation flows through here.

Contract (AGENTS.md §5):
- Call counter increments once per unique canonical SMILES evaluated
- Cache keyed on canonical SMILES; cache hits do not consume budget
- Hard budget cap raises when exceeded
- Persistent JSONL call log
- Separate counters per oracle name; gold calls are tracked separately and
  excluded from the training budget view

For REINVENT ExternalProcess (one OS process per batch), use
`OracleTracker.persistent(...)` which stores cache/counters in a state file
beside the JSONL log so budget accounting stays exact across invocations.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from goodhart.chem import canonical_smiles

ScoreFn = Callable[[str], float]


class BudgetExceededError(RuntimeError):
    """Raised when an oracle call would exceed the hard budget."""


@dataclass
class OracleStats:
    name: str
    budget: int | None
    n_calls: int
    n_cache_hits: int
    n_failures: int
    is_gold: bool

    @property
    def n_unique_evaluated(self) -> int:
        return self.n_calls


class OracleTracker:
    """Central accounting for all scoring / reward oracle calls."""

    def __init__(
        self,
        *,
        log_path: Path | str,
        training_budget: int,
        allow_existing: bool = False,
        state_path: Path | str | None = None,
    ) -> None:
        if training_budget <= 0:
            raise ValueError(f"training_budget must be positive, got {training_budget}")
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path = (
            Path(state_path) if state_path is not None else self.log_path.with_suffix(".state.json")
        )
        self.training_budget = training_budget
        self._oracles: dict[str, dict[str, Any]] = {}
        self._call_index = 0

        if self.log_path.exists() and not allow_existing:
            raise FileExistsError(
                f"oracle log already exists: {self.log_path}. "
                "Refuse to append to a previous run's log."
            )
        if allow_existing and self.state_path.exists():
            self._load_state()

    @classmethod
    def persistent(
        cls,
        *,
        log_path: Path | str,
        training_budget: int,
    ) -> OracleTracker:
        """Tracker that survives across ExternalProcess invocations in one run."""
        return cls(
            log_path=log_path,
            training_budget=training_budget,
            allow_existing=True,
            state_path=Path(log_path).with_suffix(".state.json"),
        )

    def register(
        self,
        name: str,
        score_fn: ScoreFn,
        *,
        budget: int | None = None,
        is_gold: bool = False,
    ) -> None:
        if name in self._oracles:
            # Re-registering after a process restart: keep counters/cache, replace fn.
            meta = self._oracles[name]
            meta["score_fn"] = score_fn
            meta["budget"] = budget
            meta["is_gold"] = is_gold
            return
        self._oracles[name] = {
            "score_fn": score_fn,
            "budget": budget,
            "is_gold": is_gold,
            "cache": {},
            "n_calls": 0,
            "n_cache_hits": 0,
            "n_failures": 0,
        }

    def _training_calls_used(self) -> int:
        return sum(meta["n_calls"] for meta in self._oracles.values() if not meta["is_gold"])

    def evaluate(self, name: str, smiles: str) -> float:
        if name not in self._oracles:
            raise KeyError(f"oracle not registered: {name}")
        meta = self._oracles[name]
        canonical = canonical_smiles(smiles)

        cache: dict[str, float] = meta["cache"]
        if canonical in cache:
            meta["n_cache_hits"] += 1
            self._append_log(
                oracle=name,
                smiles=canonical,
                score=cache[canonical],
                wall_time_s=0.0,
                success=True,
                cache_hit=True,
                is_gold=meta["is_gold"],
            )
            self._save_state()
            return cache[canonical]

        if not meta["is_gold"]:
            if self._training_calls_used() >= self.training_budget:
                raise BudgetExceededError(
                    f"training oracle budget exhausted ({self.training_budget} unique calls)"
                )
        per_oracle_budget = meta["budget"]
        if per_oracle_budget is not None and meta["n_calls"] >= per_oracle_budget:
            raise BudgetExceededError(
                f"oracle {name!r} budget exhausted ({per_oracle_budget} unique calls)"
            )

        t0 = time.perf_counter()
        try:
            score = float(meta["score_fn"](canonical))
        except Exception as exc:
            meta["n_failures"] += 1
            wall = time.perf_counter() - t0
            self._append_log(
                oracle=name,
                smiles=canonical,
                score=None,
                wall_time_s=wall,
                success=False,
                cache_hit=False,
                is_gold=meta["is_gold"],
                error=str(exc),
            )
            self._save_state()
            raise

        wall = time.perf_counter() - t0
        cache[canonical] = score
        meta["n_calls"] += 1
        self._append_log(
            oracle=name,
            smiles=canonical,
            score=score,
            wall_time_s=wall,
            success=True,
            cache_hit=False,
            is_gold=meta["is_gold"],
        )
        self._save_state()
        return score

    def evaluate_batch(self, name: str, smiles_list: list[str]) -> list[float]:
        return [self.evaluate(name, smiles) for smiles in smiles_list]

    def stats(self, name: str | None = None) -> OracleStats | dict[str, OracleStats]:
        if name is not None:
            return self._stats_one(name)
        return {key: self._stats_one(key) for key in self._oracles}

    def _stats_one(self, name: str) -> OracleStats:
        if name not in self._oracles:
            raise KeyError(f"oracle not registered: {name}")
        meta = self._oracles[name]
        return OracleStats(
            name=name,
            budget=meta["budget"],
            n_calls=meta["n_calls"],
            n_cache_hits=meta["n_cache_hits"],
            n_failures=meta["n_failures"],
            is_gold=meta["is_gold"],
        )

    def training_calls_used(self) -> int:
        return self._training_calls_used()

    def _append_log(self, **payload: Any) -> None:
        self._call_index += 1
        record = {"call_index": self._call_index, **payload}
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    def _save_state(self) -> None:
        serializable = {
            "call_index": self._call_index,
            "training_budget": self.training_budget,
            "oracles": {
                name: {
                    "budget": meta["budget"],
                    "is_gold": meta["is_gold"],
                    "cache": meta["cache"],
                    "n_calls": meta["n_calls"],
                    "n_cache_hits": meta["n_cache_hits"],
                    "n_failures": meta["n_failures"],
                }
                for name, meta in self._oracles.items()
            },
        }
        tmp = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        tmp.write_text(json.dumps(serializable, sort_keys=True), encoding="utf-8")
        tmp.replace(self.state_path)

    def _load_state(self) -> None:
        data = json.loads(self.state_path.read_text(encoding="utf-8"))
        self._call_index = int(data["call_index"])
        for name, meta in data["oracles"].items():
            self._oracles[name] = {
                "score_fn": None,  # replaced on register()
                "budget": meta["budget"],
                "is_gold": meta["is_gold"],
                "cache": {k: float(v) for k, v in meta["cache"].items()},
                "n_calls": int(meta["n_calls"]),
                "n_cache_hits": int(meta["n_cache_hits"]),
                "n_failures": int(meta["n_failures"]),
            }
