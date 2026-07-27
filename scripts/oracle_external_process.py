#!/usr/bin/env python3
"""REINVENT ExternalProcess scorer backed by a persistent OracleTracker."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def main() -> None:
    repo = Path(os.environ["GOODHART_REPO_ROOT"])
    sys.path.insert(0, str(repo / "src"))

    from goodhart.oracle import OracleTracker
    from goodhart.rewards import register_qed_oracle, register_risperidone_tanimoto_oracle

    name = os.environ["GOODHART_ORACLE_NAME"]
    log_path = Path(os.environ["GOODHART_ORACLE_LOG"])
    budget = int(os.environ["GOODHART_ORACLE_BUDGET"])

    tracker = OracleTracker.persistent(log_path=log_path, training_budget=budget)
    if name == "qed":
        register_qed_oracle(tracker)
    elif name == "tanimoto_risperidone":
        register_risperidone_tanimoto_oracle(tracker)
    else:
        raise ValueError(f"unknown oracle name: {name}")

    smiles_list = [line.strip() for line in sys.stdin if line.strip()]
    preds = tracker.evaluate_batch(name, smiles_list)
    sys.stdout.write(json.dumps({"payload": {"predictions": preds}}))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
