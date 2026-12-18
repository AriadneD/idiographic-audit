#!/usr/bin/env python3
"""CrossCheck decision-threshold robustness for reading R1 (ridge), same grid as the other datasets:
interval level 90/95/99% x seed rule 1/2/3 of 3. Counts cells whose verdict differs from the main rule (95%, 2 of 3)."""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from dpaudit.profile import within_ccc
from dpaudit.crosscheck import ITEMS

rng = np.random.default_rng(0); B = 1000
res, changed = {}, 0
for item in ITEMS:
    for split in ["TP", "SW"]:
        lows = {lv: [] for lv in [90, 95, 99]}
        for s in range(3):
            t = pd.read_pickle(f"results/contrast_cc/tables/crosscheck_{item}_{split}_s{s}.pkl")
            pid, y, p, c = t.pid.to_numpy(), t.y.to_numpy(float), t.L2.to_numpy(float), t.C.to_numpy(float)
            pids = np.unique(pid); idx = {q: np.flatnonzero(pid == q) for q in pids}
            W, M = [], []
            for _ in range(B):
                ix = np.concatenate([idx[q] for q in pids[rng.integers(0, len(pids), len(pids))]])
                a = within_ccc(pid[ix], y[ix], p[ix]); W.append(a); M.append(a - within_ccc(pid[ix], y[ix], c[ix]))
            W, M = np.array(W), np.array(M)
            for lv in lows:
                q = (100 - lv) / 2
                lows[lv].append(bool(np.nanpercentile(W, q) > 0 and np.nanpercentile(M, q) > 0))
        verdicts = {f"{lv}_{k}of3": sum(lows[lv]) >= k for lv in lows for k in (1, 2, 3)}
        main = verdicts["95_2of3"]
        res[f"{item}_{split}"] = {"main": main, "verdicts": verdicts, "any_change": any(v != main for v in verdicts.values())}
        changed += res[f"{item}_{split}"]["any_change"]
        print(item, split, "main", main, "changes", [k for k, v in verdicts.items() if v != main], flush=True)
res["cells_changed"] = int(changed); res["cells"] = 2 * len(ITEMS)
json.dump(res, open("results/new/crosscheck_thresholds.json", "w"), indent=1)
print("cells changed", changed, "of", 2 * len(ITEMS))
