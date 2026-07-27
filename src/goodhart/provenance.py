"""Environment provenance stamping.

Rationale: descriptor values (QED, logP, SA) and fingerprint hashing can shift
between RDKit releases. If that drifts mid-project, previously computed numbers
silently stop being comparable to new ones. Stamping every experiment with the
exact environment makes drift *detectable* instead of silent.

Usage:
    from goodhart.provenance import stamp, write_stamp, assert_matches_baseline

    write_stamp(Path("experiments/stage4-run1"))       # at run start
    assert_matches_baseline(Path("experiments/stage4-run1"))  # before comparing runs
"""

from __future__ import annotations

import importlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

# Packages whose version can change a computed number. Add to this list rather
# than assuming; a package absent from here is a package that can drift unnoticed.
TRACKED_PACKAGES = (
    "rdkit",
    "numpy",
    "scipy",
    "sklearn",
    "pandas",
    "torch",
    "molscore",
    "tdc",
)

STAMP_FILENAME = "provenance.json"
BASELINE_PATH = Path("configs/provenance-baseline.json")

# Versions of these must match the baseline exactly for numbers to be comparable.
# RDKit is the critical one: it produces the descriptors themselves.
STRICT_KEYS = ("rdkit", "numpy")


def _pkg_version(name: str) -> str | None:
    try:
        mod = importlib.import_module(name)
    except Exception:
        return None
    return getattr(mod, "__version__", "unknown")


def _git_sha(repo: Path | str = ".") -> str | None:
    """Short SHA of a git repo, with a dirty flag. None if not a repo."""
    try:
        sha = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
        return f"{sha}-dirty" if dirty else sha
    except Exception:
        return None


def stamp(extra_repos: dict[str, str | Path] | None = None) -> dict[str, Any]:
    """Build a provenance record for the current environment.

    extra_repos: label -> path for external dependencies pinned by checkout
                 (e.g. {"reinvent4": "~/src/REINVENT4"}). REINVENT's behaviour
                 affects results, so its SHA belongs in the record.
    """
    packages = {name: _pkg_version(name) for name in TRACKED_PACKAGES}

    repos = {"goodhart-mol": _git_sha(".")}
    for label, path in (extra_repos or {}).items():
        repos[label] = _git_sha(Path(path).expanduser())

    record: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": packages,
        "repos": repos,
    }

    # CUDA details only if torch is present; never fabricate them.
    try:
        import torch  # noqa: PLC0415

        record["cuda"] = {
            "available": torch.cuda.is_available(),
            "version": torch.version.cuda,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
    except Exception:
        record["cuda"] = None

    return record


def write_stamp(
    experiment_dir: Path | str,
    extra_repos: dict[str, str | Path] | None = None,
) -> Path:
    """Write provenance.json into an experiment directory. Call at run start."""
    d = Path(experiment_dir)
    d.mkdir(parents=True, exist_ok=True)
    out = d / STAMP_FILENAME
    out.write_text(json.dumps(stamp(extra_repos), indent=2, sort_keys=True))
    return out


class ProvenanceMismatch(RuntimeError):
    """Raised when an environment differs from the recorded baseline."""


def compare(record: dict[str, Any], baseline: dict[str, Any]) -> dict[str, tuple]:
    """Return {key: (baseline_value, current_value)} for every differing package."""
    diffs = {}
    base_pkgs = baseline.get("packages", {})
    cur_pkgs = record.get("packages", {})
    for name in set(base_pkgs) | set(cur_pkgs):
        b, c = base_pkgs.get(name), cur_pkgs.get(name)
        if b != c:
            diffs[name] = (b, c)
    return diffs


def assert_matches_baseline(
    experiment_dir: Path | str | None = None,
    baseline_path: Path | str = BASELINE_PATH,
    strict_keys: tuple[str, ...] = STRICT_KEYS,
) -> dict[str, tuple]:
    """Compare current env to the committed baseline.

    Raises ProvenanceMismatch if any STRICT_KEYS package differs — those change
    computed values, so cross-run comparison would be invalid. Non-strict
    differences are returned for logging, not raised.
    """
    bp = Path(baseline_path)
    if not bp.exists():
        raise ProvenanceMismatch(
            f"No provenance baseline at {bp}. Create it once with:\n"
            f"  python -m goodhart.provenance --write-baseline"
        )

    baseline = json.loads(bp.read_text())
    record = (
        stamp()
        if experiment_dir is None
        else json.loads((Path(experiment_dir) / STAMP_FILENAME).read_text())
    )

    diffs = compare(record, baseline)
    breaking = {k: v for k, v in diffs.items() if k in strict_keys}
    if breaking:
        lines = [f"  {k}: baseline={v[0]!r} current={v[1]!r}" for k, v in breaking.items()]
        raise ProvenanceMismatch(
            "Environment differs from baseline in value-affecting packages:\n"
            + "\n".join(lines)
            + "\n\nNumbers produced now are NOT comparable to earlier runs."
            "\nEither restore the baseline environment, or re-run all comparison"
            "\narms under the new one and record the change in docs/DECISIONS.md."
        )
    return diffs


def _main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Environment provenance.")
    p.add_argument(
        "--write-baseline",
        action="store_true",
        help=f"write current env as the baseline at {BASELINE_PATH}",
    )
    p.add_argument("--check", action="store_true", help="check current env against baseline")
    args = p.parse_args()

    if args.write_baseline:
        BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
        BASELINE_PATH.write_text(json.dumps(stamp(), indent=2, sort_keys=True))
        print(f"baseline written: {BASELINE_PATH}")
    elif args.check:
        diffs = assert_matches_baseline()
        print(
            "OK — no value-affecting drift."
            if not diffs
            else f"OK, but non-critical drift: {diffs}"
        )
    else:
        print(json.dumps(stamp(), indent=2, sort_keys=True))


if __name__ == "__main__":
    _main()
