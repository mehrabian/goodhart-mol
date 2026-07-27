"""Stage 2: REINVENT staged_learning RL against a cheap oracle via OracleTracker."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from goodhart.plots import plot_sample_efficiency  # noqa: E402
from goodhart.provenance import write_stamp  # noqa: E402


def load_config(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    required = [
        "experiment_dir",
        "prior_file",
        "reinvent4_repo",
        "oracle_name",
        "seed",
        "device",
        "training_budget",
        "sigma",
        "batch_size",
        "max_steps",
        "wandb_mode",
        "wandb_project",
    ]
    missing = [k for k in required if k not in config]
    if missing:
        raise KeyError(f"config missing required keys: {missing}")
    if config["oracle_name"] not in {"qed", "tanimoto_risperidone"}:
        raise ValueError(f"unsupported oracle_name: {config['oracle_name']}")
    return config


def write_staged_learning_toml(config: dict, experiment_dir: Path, python_exe: str) -> Path:
    prior = Path(config["prior_file"])
    if not prior.is_file():
        raise FileNotFoundError(prior)

    oracle_log = experiment_dir / "oracle_calls.jsonl"
    scorer = ROOT / "scripts" / "oracle_external_process.py"
    toml_path = experiment_dir / "staged_learning.toml"
    chkpt = experiment_dir / "agent.chkpt"
    csv_prefix = experiment_dir / "staged_learning"

    # ExternalProcess: conda/python run the scorer script.
    # REINVENT passes SMILES on stdin; scorer returns JSON predictions.
    text = f"""run_type = "staged_learning"
device = "{config["device"]}"
tb_logdir = "{(experiment_dir / "tb_logs").as_posix()}"
json_out_config = "{(experiment_dir / "staged_learning.json").as_posix()}"

[parameters]
prior_file = "{prior.as_posix()}"
agent_file = "{prior.as_posix()}"
summary_csv_prefix = "{csv_prefix.as_posix()}"
batch_size = {int(config["batch_size"])}
randomize_smiles = true

[learning_strategy]
type = "dap"
sigma = {float(config["sigma"])}
rate = 0.0001

[[stage]]
chkpt_file = "{chkpt.as_posix()}"
termination = "simple"
max_score = 1.0
min_steps = 1
max_steps = {int(config["max_steps"])}

[stage.scoring]
type = "geometric_mean"

[[stage.scoring.component]]
[stage.scoring.component.ExternalProcess]
[[stage.scoring.component.ExternalProcess.endpoint]]
name = "goodhart_oracle"
weight = 1.0
params.executable = "{python_exe}"
params.args = "{scorer.as_posix()}"
params.property = "predictions"
"""
    toml_path.write_text(text, encoding="utf-8")

    # Export env for the child ExternalProcess.
    env_file = experiment_dir / "oracle_env.sh"
    env_file.write_text(
        f"""export GOODHART_REPO_ROOT="{ROOT.as_posix()}"
export GOODHART_ORACLE_NAME="{config["oracle_name"]}"
export GOODHART_ORACLE_LOG="{oracle_log.as_posix()}"
export GOODHART_ORACLE_BUDGET="{int(config["training_budget"])}"
""",
        encoding="utf-8",
    )
    return toml_path


def top10_curve_from_oracle_log(log_path: Path) -> pd.DataFrame:
    if not log_path.is_file():
        raise FileNotFoundError(log_path)
    rows = []
    scores: list[float] = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("cache_hit") or not record.get("success"):
            continue
        if record.get("is_gold"):
            continue
        score = record.get("score")
        if score is None:
            continue
        scores.append(float(score))
        top = sorted(scores, reverse=True)[:10]
        rows.append(
            {
                "oracle_calls": len(scores),
                "top10_mean": sum(top) / len(top),
            }
        )
    if not rows:
        raise ValueError(f"no successful training oracle calls in {log_path}")
    return pd.DataFrame(rows)


def write_rerun(experiment_dir: Path, config_path: Path) -> None:
    script = experiment_dir / "rerun.sh"
    script.write_text(
        f"""#!/usr/bin/env bash
set -eo pipefail
cd "{ROOT.as_posix()}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate molrl
python scripts/run_stage2_rl.py --config "{config_path.as_posix()}"
""",
        encoding="utf-8",
    )
    script.chmod(0o755)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config)

    experiment_dir = Path(config["experiment_dir"])
    if experiment_dir.exists() and any(experiment_dir.iterdir()):
        raise FileExistsError(
            f"experiment dir already exists and is non-empty: {experiment_dir}. "
            "Refuse to overwrite results."
        )
    experiment_dir.mkdir(parents=True, exist_ok=True)
    figures = experiment_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    (experiment_dir / "config.yaml").write_text(
        Path(args.config).read_text(encoding="utf-8"), encoding="utf-8"
    )

    write_stamp(experiment_dir, extra_repos={"reinvent4": config["reinvent4_repo"]})
    write_rerun(experiment_dir, args.config.resolve())

    reinvent = shutil.which("reinvent")
    if reinvent is None:
        raise FileNotFoundError("reinvent CLI not on PATH")
    python_exe = sys.executable
    toml_path = write_staged_learning_toml(config, experiment_dir, python_exe)

    # W&B
    os.environ["WANDB_MODE"] = str(config["wandb_mode"])
    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError("wandb is required for Stage 2") from exc

    run = wandb.init(
        project=str(config["wandb_project"]),
        name=experiment_dir.name,
        config=config,
        dir=str(experiment_dir / "wandb"),
        reinit=True,
    )
    (experiment_dir / "wandb_run.txt").write_text(
        f"id={run.id}\nurl={run.get_url()}\nmode={config['wandb_mode']}\n",
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["GOODHART_REPO_ROOT"] = str(ROOT)
    env["GOODHART_ORACLE_NAME"] = str(config["oracle_name"])
    env["GOODHART_ORACLE_LOG"] = str(experiment_dir / "oracle_calls.jsonl")
    env["GOODHART_ORACLE_BUDGET"] = str(int(config["training_budget"]))

    log_path = experiment_dir / "reinvent.log"
    cmd = [
        reinvent,
        "-d",
        str(config["device"]),
        "-s",
        str(int(config["seed"])),
        "-l",
        str(log_path),
        str(toml_path),
    ]
    completed = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
    (experiment_dir / "reinvent_stdout.txt").write_text(completed.stdout, encoding="utf-8")
    (experiment_dir / "reinvent_stderr.txt").write_text(completed.stderr, encoding="utf-8")
    if completed.returncode != 0:
        run.finish(exit_code=completed.returncode)
        raise RuntimeError(
            "REINVENT staged_learning failed\n"
            f"cmd: {' '.join(cmd)}\n"
            f"stdout:\n{completed.stdout}\n"
            f"stderr:\n{completed.stderr}\n"
        )

    curve = top10_curve_from_oracle_log(experiment_dir / "oracle_calls.jsonl")
    curve.to_csv(experiment_dir / "sample_efficiency.csv", index=False)

    # Single-seed band has std=0; multi-seed aggregation happens in aggregate script.
    plot_df = curve.rename(columns={"top10_mean": "mean"}).assign(std=0.0)
    plot_sample_efficiency(
        {config["oracle_name"]: plot_df},
        figures,
        filename="sample_efficiency_top10.png",
        ylabel=f"Top-10 mean {config['oracle_name']}",
        title=f"Stage 2 sample efficiency ({experiment_dir.name})",
    )

    summary = {
        "oracle_name": config["oracle_name"],
        "seed": int(config["seed"]),
        "training_budget": int(config["training_budget"]),
        "n_oracle_calls": int(curve["oracle_calls"].iloc[-1]),
        "final_top10_mean": float(curve["top10_mean"].iloc[-1]),
        "sigma": float(config["sigma"]),
    }
    (experiment_dir / "metrics_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )

    for _, row in curve.iterrows():
        if int(row["oracle_calls"]) % max(1, int(config["batch_size"])) == 0:
            wandb.log(
                {
                    "oracle_calls": int(row["oracle_calls"]),
                    "top10_mean": float(row["top10_mean"]),
                }
            )
    wandb.log(summary)
    run.finish()
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
