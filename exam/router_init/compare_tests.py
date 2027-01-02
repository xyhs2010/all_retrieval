"""Paired comparison of test_*.json files against a baseline (per-item correctness).
Prints acc and diff vs baseline with paired-bootstrap 95% CI.
Usage: python compare_tests.py normal task_neuron task_router ...
"""
import json
import sys
from pathlib import Path

import numpy as np

D = Path(__file__).parent
tags = sys.argv[1:]
res = {t: json.loads((D / f"test_{t}.json").read_text()) for t in tags if (D / f"test_{t}.json").exists()}
base = tags[0]
tasks = [k[:-6] for k in res[base] if k.endswith("_items")]
rng = np.random.default_rng(0)
print("task".ljust(16) + "".join(t.ljust(26) for t in res))
for task in tasks:
    b = np.array(res[base][f"{task}_items"], dtype=float)
    idx = rng.integers(0, len(b), size=(2000, len(b)))
    row = task.ljust(16) + f"{100 * b.mean():.2f}".ljust(26)
    for t in list(res)[1:]:
        x = np.array(res[t][f"{task}_items"], dtype=float)
        d = x - b
        bs = d[idx].mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        row += f"{100 * x.mean():.2f} ({100 * d.mean():+.2f} [{100 * lo:+.2f},{100 * hi:+.2f}])".ljust(26)
    print(row + f"  n={len(b)}")
print("lambada_nll".ljust(16) + "".join(f"{r['lambada_nll']:.4f}".ljust(26) for r in res.values()))
