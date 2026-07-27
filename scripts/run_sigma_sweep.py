#!/usr/bin/env python3
"""Stage 4 sigma/KL sweep: vary optimization pressure and watch proxy vs gold.

Why sweep sigma
---------------
The retrospective Stage 4 analysis compares proxy and gold at a *single* KL
strength (sigma=128), which cannot separate two explanations of a weak effect:
the proxy might be well aligned with gold, or the agent might simply never have
pushed far enough from the prior to expose a misalignment. Sigma is the knob that
controls exactly that. In REINVENT's DAP loss, sigma scales the reward against
the prior-likelihood term, so larger sigma buys more proxy at the cost of more
drift from the prior.

The prediction being tested: proxy AUC should rise monotonically with sigma,
while gold AUC rises, peaks, and then falls once the agent starts exploiting
proxy-specific structure. The turnover point is the interesting quantity.

Design
------
- sigma in {32, 64, 128, 256, 512, 1024} — half and double around the Stage 2
  value, spanning a 32x range.
- 3 seeds per cell, so a difference can be told from seed noise.
- Both arms (QED and Tanimoto-to-risperidone), because the retrospective analysis
  showed they have very different proxy/gold alignment and the sweep should show
  that difference widening.

The sigma=128 cells reuse the committed Stage 2 runs rather than re-running them.
Those runs already used identical settings (same prior, batch_size=64,
max_steps=150, training_budget=10000, seeds 42/43/44), so re-running would burn
~3 GPU-hours to reproduce numbers already in the repo. The reuse is recorded
explicitly in the manifest.

Resumability
------------
A run is considered complete when its `metrics_summary.json` exists. Completed
cells are skipped, so the sweep can be interrupted and restarted without losing
or duplicating work — necessary for a multi-hour job.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_SIGMAS = (32.0, 64.0, 128.0, 256.0, 512.0, 1024.0)
DEFAULT_SEEDS = (42, 43, 44)
ARMS = {
    "qed": "stage2-drd2-qed",
    "tanimoto_risperidone": "stage2-drd2-tanimoto-risperidone",
}
REUSED_SIGMA = 128.0

# Settings held fixed across every cell so sigma is the only variable.
FIXED = {
    "prior_file": "/home/hadim/src/REINVENT4/priors/reinvent.prior",
    "reinvent4_repo": "/home/hadim/src/REINVENT4",
    "device": "cuda:0",
    "training_budget": 10000,
    "batch_size": 64,
    "max_steps": 150,
    "wandb_mode": "offline",
    "wandb_project": "goodhart-mol",
    "target": "DRD2",
}


@dataclass(frozen=True)
class Cell:
    arm: str
    sigma: float
    seed: int
    experiment_dir: Path
    config_path: Path | None
    reused: bool

    @property
    def label(self) -> str:
        return f"{self.arm}/sigma-{self.sigma:g}/seed-{self.seed}"

    def is_complete(self) -> bool:
        return (self.experiment_dir / "metrics_summary.json").is_file()


def build_cells(
    *,
    sweep_dir: Path,
    config_dir: Path,
    sigmas: tuple[float, ...],
    seeds: tuple[int, ...],
    experiments_dir: Path,
) -> list[Cell]:
    """Enumerate every sweep cell, wiring sigma=128 to the existing Stage 2 runs."""
    cells: list[Cell] = []
    for arm, stage2_dir_name in ARMS.items():
        for sigma in sigmas:
            for seed in seeds:
                if sigma == REUSED_SIGMA:
                    existing = experiments_dir / stage2_dir_name / f"seed-{seed}"
                    if not (existing / "oracle_calls.jsonl").is_file():
                        raise FileNotFoundError(
                            f"expected to reuse Stage 2 run at {existing} for "
                            f"sigma={sigma:g}, but its oracle log is missing"
                        )
                    cells.append(
                        Cell(
                            arm=arm,
                            sigma=sigma,
                            seed=seed,
                            experiment_dir=existing,
                            config_path=None,
                            reused=True,
                        )
                    )
                    continue

                experiment_dir = sweep_dir / arm / f"sigma-{sigma:g}" / f"seed-{seed}"
                config_path = config_dir / f"{arm}__sigma-{sigma:g}__seed-{seed}.yaml"
                cells.append(
                    Cell(
                        arm=arm,
                        sigma=sigma,
                        seed=seed,
                        experiment_dir=experiment_dir,
                        config_path=config_path,
                        reused=False,
                    )
                )
    return cells


def write_config(cell: Cell) -> Path:
    if cell.config_path is None:
        raise ValueError(f"{cell.label} is a reused run and has no generated config")
    config = {
        "experiment_dir": cell.experiment_dir.as_posix(),
        "oracle_name": cell.arm,
        "seed": cell.seed,
        "sigma": cell.sigma,
        **FIXED,
    }
    cell.config_path.parent.mkdir(parents=True, exist_ok=True)
    cell.config_path.write_text(
        yaml.safe_dump(config, sort_keys=True), encoding="utf-8"
    )
    return cell.config_path


def run_cell(cell: Cell, *, log_dir: Path) -> dict:
    """Run one RL job as a subprocess. Never raises; the outcome is returned."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{cell.arm}__sigma-{cell.sigma:g}__seed-{cell.seed}.log"
    config_path = write_config(cell)

    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "run_stage2_rl.py"),
        "--config",
        str(config_path),
    ]
    started = time.time()
    with log_path.open("w", encoding="utf-8") as handle:
        handle.write(f"# {' '.join(cmd)}\n")
        handle.flush()
        completed = subprocess.run(
            cmd, stdout=handle, stderr=subprocess.STDOUT, cwd=str(ROOT), check=False
        )
    elapsed = time.time() - started

    return {
        "label": cell.label,
        "returncode": completed.returncode,
        "elapsed_s": elapsed,
        "log_path": str(log_path),
        "complete": cell.is_complete(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep-dir", type=Path, default=Path("experiments/stage4-sigma-sweep"))
    parser.add_argument("--config-dir", type=Path, default=Path("configs/sweep"))
    parser.add_argument("--experiments-dir", type=Path, default=Path("experiments"))
    parser.add_argument(
        "--sigmas",
        type=float,
        nargs="+",
        default=list(DEFAULT_SIGMAS),
        help="sigma values to sweep",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument(
        "--max-parallel",
        type=int,
        default=5,
        help="concurrent RL jobs; peak GPU use is ~0.8 GiB per job",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="write configs and print the plan without launching anything",
    )
    args = parser.parse_args()

    cells = build_cells(
        sweep_dir=args.sweep_dir,
        config_dir=args.config_dir,
        sigmas=tuple(args.sigmas),
        seeds=tuple(args.seeds),
        experiments_dir=args.experiments_dir,
    )

    reused = [c for c in cells if c.reused]
    todo = [c for c in cells if not c.reused and not c.is_complete()]
    done = [c for c in cells if not c.reused and c.is_complete()]

    print(f"total cells:      {len(cells)}")
    print(f"  reused (s=128): {len(reused)}")
    print(f"  already done:   {len(done)}")
    print(f"  to run:         {len(todo)}")
    if todo:
        estimate_h = len(todo) * 27 / 60 / max(1, args.max_parallel)
        print(
            f"  estimated wall time at {args.max_parallel}x parallel: "
            f"~{estimate_h:.1f} h (27 min/run observed in Stage 2)"
        )

    args.sweep_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "sigmas": list(args.sigmas),
        "seeds": list(args.seeds),
        "arms": list(ARMS),
        "fixed_settings": FIXED,
        "reused_sigma": REUSED_SIGMA,
        "reuse_note": (
            "sigma=128 cells point at the committed Stage 2 runs, which used "
            "identical settings. They were not re-run."
        ),
        "cells": [
            {
                "arm": c.arm,
                "sigma": c.sigma,
                "seed": c.seed,
                "experiment_dir": c.experiment_dir.as_posix(),
                "reused": c.reused,
            }
            for c in cells
        ],
    }
    (args.sweep_dir / "sweep_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"wrote {args.sweep_dir / 'sweep_manifest.json'}")

    if args.dry_run:
        for cell in todo:
            write_config(cell)
        print(f"dry run: wrote {len(todo)} configs under {args.config_dir}, launched nothing")
        return

    if not todo:
        print("nothing to run")
        return

    log_dir = args.sweep_dir / "logs"
    results: list[dict] = []
    started = time.time()

    with ThreadPoolExecutor(max_workers=args.max_parallel) as pool:
        futures = {pool.submit(run_cell, cell, log_dir=log_dir): cell for cell in todo}
        for index, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            results.append(result)
            status = "ok" if result["returncode"] == 0 and result["complete"] else "FAILED"
            print(
                f"[{index}/{len(todo)}] {status} {result['label']} "
                f"({result['elapsed_s'] / 60:.1f} min, "
                f"total elapsed {(time.time() - started) / 60:.1f} min)",
                flush=True,
            )

    failures = [r for r in results if r["returncode"] != 0 or not r["complete"]]
    (args.sweep_dir / "sweep_run_results.json").write_text(
        json.dumps(
            {
                "finished_at_utc": datetime.now(UTC).isoformat(),
                "total_wall_time_min": (time.time() - started) / 60,
                "max_parallel": args.max_parallel,
                "n_run": len(results),
                "n_failed": len(failures),
                "results": sorted(results, key=lambda r: r["label"]),
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    print(f"\n{len(results) - len(failures)} / {len(results)} runs succeeded")
    if failures:
        print("FAILURES (see logs):")
        for failure in failures:
            print(f"  {failure['label']} -> {failure['log_path']}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
