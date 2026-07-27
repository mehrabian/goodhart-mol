"""Stage 1: sample from the REINVENT prior and compute generative metrics."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from goodhart.chem import describe, parse_smiles  # noqa: E402
from goodhart.metrics import compute_generative_metrics  # noqa: E402
from goodhart.plots import plot_property_histograms, plot_qed_sa_scatter  # noqa: E402
from goodhart.provenance import write_stamp  # noqa: E402
from goodhart.sample_prior import read_sampled_smiles, sample_prior  # noqa: E402


def load_config(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"config must be a mapping: {path}")
    required = [
        "experiment_dir",
        "prior_file",
        "num_smiles",
        "seed",
        "device",
        "reference_csv",
        "reinvent4_repo",
    ]
    missing = [key for key in required if key not in config]
    if missing:
        raise KeyError(f"config missing required keys: {missing}")
    return config


def read_reference_smiles(csv_path: Path) -> list[str]:
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"novelty reference CSV not found: {csv_path}. "
            "Run: python scripts/fetch_chembl_drd2.py --out-dir data/reference"
        )
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "smiles" not in reader.fieldnames:
            raise KeyError(f"reference CSV must have a 'smiles' column: {csv_path}")
        smiles = [row["smiles"] for row in reader if row.get("smiles")]
    if len(smiles) == 0:
        raise ValueError(f"reference CSV has no SMILES rows: {csv_path}")
    return smiles


def write_rerun_script(experiment_dir: Path, config_path: Path) -> Path:
    script = experiment_dir / "rerun.sh"
    text = f"""#!/usr/bin/env bash
set -eo pipefail
cd "{ROOT.as_posix()}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate molrl
python scripts/run_stage1_baseline.py --config "{config_path.as_posix()}"
"""
    script.write_text(text, encoding="utf-8")
    script.chmod(0o755)
    return script


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    experiment_dir = Path(config["experiment_dir"])
    experiment_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = experiment_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Persist the exact config used.
    (experiment_dir / "config.yaml").write_text(
        Path(args.config).read_text(encoding="utf-8"), encoding="utf-8"
    )

    write_stamp(
        experiment_dir,
        extra_repos={"reinvent4": config["reinvent4_repo"]},
    )

    samples_csv = experiment_dir / "samples.csv"
    sample_prior(
        prior_file=config["prior_file"],
        output_csv=samples_csv,
        num_smiles=int(config["num_smiles"]),
        seed=int(config["seed"]),
        device=str(config["device"]),
        work_dir=experiment_dir / "reinvent_work",
    )
    generated = read_sampled_smiles(samples_csv)
    reference = read_reference_smiles(Path(config["reference_csv"]))

    metrics = compute_generative_metrics(generated, reference_smiles=reference)
    metrics_path = experiment_dir / "metrics_summary.json"
    metrics_path.write_text(
        json.dumps(metrics.as_dict(), indent=2, sort_keys=True), encoding="utf-8"
    )

    parsed = parse_smiles(generated)
    panels = [describe(mol) for mol in parsed.molecules]
    plot_property_histograms(panels, figures_dir)
    plot_qed_sa_scatter(panels, figures_dir)

    # Descriptor table for valid molecules only; failures already counted in metrics.
    desc_path = experiment_dir / "descriptors.csv"
    with desc_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "canonical_smiles",
            "molecular_weight",
            "logp",
            "qed",
            "sa_score",
            "tpsa",
            "num_rings",
            "num_rotatable_bonds",
            "num_hbd",
            "num_hba",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for mol, panel in zip(parsed.molecules, panels, strict=True):
            from rdkit import Chem

            row = panel.as_dict()
            row = {"canonical_smiles": Chem.MolToSmiles(mol), **row}
            writer.writerow(row)

    write_rerun_script(experiment_dir, args.config.resolve())

    print(json.dumps(metrics.as_dict(), indent=2, sort_keys=True))
    print(f"wrote experiment dir: {experiment_dir}")


if __name__ == "__main__":
    main()
