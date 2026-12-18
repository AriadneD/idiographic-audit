#!/usr/bin/env python3
"""History-minus-sensing balanced accuracy on held-out participants (SW split), pooled over 3 seeds.

Reads the row-level predictions cached by fairness.py (<tag>_<outcome>_SW_<seed>.pkl). For each
participant bootstrap resample, the difference is computed within each seed and averaged over seeds.
Prints one line per outcome: point estimate, 95% interval, and whether the interval excludes zero.
"""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score as bas

pred_dir, tag, B = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
outs = sorted({Path(f).name[len(tag) + 1:].rsplit("_SW_", 1)[0] for f in glob.glob(str(pred_dir / f"{tag}_*_SW_0.pkl"))})
rng = np.random.default_rng(0)
for o in outs:
    P = [pd.read_pickle(pred_dir / f"{tag}_{o}_SW_{s}.pkl") for s in range(3)]
    diff = lambda dfs: np.mean([bas(d.e, d.p_hist) - bas(d.e, d.p_sens) for d in dfs])  # noqa: E731
    hist = np.mean([bas(d.e, d.p_hist) for d in P]); sens = np.mean([bas(d.e, d.p_sens) for d in P])
    pids = P[0].pid.unique(); idx = [{p: np.flatnonzero(d.pid.to_numpy() == p) for p in pids} for d in P]
    draws = []
    for _ in range(B):
        pick = pids[rng.integers(0, len(pids), len(pids))]
        dfs = [d.iloc[np.concatenate([ix[p] for p in pick])] for d, ix in zip(P, idx)]
        if all(x.e.nunique() == 2 for x in dfs):
            draws.append(diff(dfs))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    print(f"{tag} {o}: history {hist:.2f} sensing {sens:.2f} diff {hist - sens:+.3f} CI [{lo:+.3f}, {hi:+.3f}] {'excludes 0' if lo > 0 or hi < 0 else 'includes 0'}")
