"""Throwaway: print the sweep summary as a table. Not part of the pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
data = json.loads(path.read_text(encoding="utf-8"))

for arm, payload in data["arms"].items():
    print(f"== {arm}")
    for sigma, m in sorted(payload["per_sigma"].items(), key=lambda kv: float(kv[0])):
        gop = m["gold_of_proxy_auc_top10"]
        std = gop["std"]
        print(
            f"  sigma={sigma:<6s} n={gop['n_seeds']}"
            f"  proxy={m['proxy_auc_top10']['mean']:.4f}"
            f"  gold_of_proxy={gop['mean']:.4f}"
            f" +/- {'  n/a ' if std is None else f'{std:.4f}'}"
            f"  gold_top10={m['gold_auc_top10']['mean']:.4f}"
            f"  scaffolds={m['n_scaffolds_top100_by_proxy']['mean']:.1f}"
        )
    trend = payload.get("trend")
    if trend:
        print(f"  trend: {json.dumps(trend, sort_keys=True)}")
