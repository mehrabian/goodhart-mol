"""Sample molecules from a REINVENT prior with a fixed seed.

Wraps the REINVENT `sampling` run mode. Requires the `reinvent` CLI and a
downloaded prior file. Does not invent molecules if REINVENT is unavailable —
raises with an explicit error.
"""

from __future__ import annotations

import csv
import shutil
import subprocess
import tempfile
from pathlib import Path


def _require_reinvent_cli() -> str:
    path = shutil.which("reinvent")
    if path is None:
        raise FileNotFoundError(
            "reinvent CLI not found on PATH. Install REINVENT4 into the active "
            "environment (see setup_env.sh / REINVENT4 install.py) before sampling."
        )
    return path


def write_sampling_toml(
    *,
    prior_file: Path | str,
    output_csv: Path | str,
    num_smiles: int,
    device: str,
    toml_path: Path | str,
    unique_molecules: bool = True,
    randomize_smiles: bool = True,
) -> Path:
    """Write a REINVENT sampling TOML config. No silent defaults for prior/device."""
    if num_smiles <= 0:
        raise ValueError(f"num_smiles must be positive, got {num_smiles}")
    prior = Path(prior_file)
    if not prior.is_file():
        raise FileNotFoundError(f"REINVENT prior not found: {prior}")

    out = Path(toml_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = f"""run_type = "sampling"
device = "{device}"
json_out_config = "{out.with_suffix('.json').as_posix()}"

[parameters]
model_file = "{prior.as_posix()}"
output_file = "{Path(output_csv).as_posix()}"
num_smiles = {int(num_smiles)}
unique_molecules = {"true" if unique_molecules else "false"}
randomize_smiles = {"true" if randomize_smiles else "false"}
"""
    out.write_text(text, encoding="utf-8")
    return out


def sample_prior(
    *,
    prior_file: Path | str,
    output_csv: Path | str,
    num_smiles: int,
    seed: int,
    device: str,
    work_dir: Path | str | None = None,
) -> Path:
    """Sample `num_smiles` from the prior with a fixed seed. Returns the CSV path."""
    reinvent = _require_reinvent_cli()
    output = Path(output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)

    if work_dir is None:
        tmp = tempfile.TemporaryDirectory(prefix="goodhart_sample_")
        work = Path(tmp.name)
        cleanup = tmp
    else:
        work = Path(work_dir)
        work.mkdir(parents=True, exist_ok=True)
        cleanup = None

    try:
        toml_path = work / "sampling.toml"
        write_sampling_toml(
            prior_file=prior_file,
            output_csv=output,
            num_smiles=num_smiles,
            device=device,
            toml_path=toml_path,
        )
        log_path = work / "sampling.log"
        cmd = [
            reinvent,
            "-d",
            device,
            "-s",
            str(seed),
            "-l",
            str(log_path),
            str(toml_path),
        ]
        completed = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if completed.returncode != 0:
            raise RuntimeError(
                "REINVENT sampling failed\n"
                f"cmd: {' '.join(cmd)}\n"
                f"stdout:\n{completed.stdout}\n"
                f"stderr:\n{completed.stderr}\n"
                f"log ({log_path}):\n{log_path.read_text() if log_path.exists() else '<missing>'}"
            )
        if not output.is_file():
            raise FileNotFoundError(f"REINVENT did not write expected output CSV: {output}")
        return output
    finally:
        if cleanup is not None:
            cleanup.cleanup()


def read_sampled_smiles(csv_path: Path | str, smiles_column: str = "SMILES") -> list[str]:
    """Read SMILES from a REINVENT sampling CSV. Raises if the column is missing."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or smiles_column not in reader.fieldnames:
            raise KeyError(
                f"SMILES column {smiles_column!r} not in {path}; " f"columns={reader.fieldnames}"
            )
        smiles = [row[smiles_column] for row in reader if row.get(smiles_column)]

    if len(smiles) == 0:
        raise ValueError(f"no SMILES found in {path}")
    return smiles
