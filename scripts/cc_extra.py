#!/usr/bin/env python3
"""CrossCheck: history-versus-sensing, nomothetic reading (R2) on held-out participants, and label lag-1 autocorrelation."""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from dpaudit.crosscheck import load_crosscheck, ITEMS
from dpaudit.profile import run_profile, within_ccc, between_ccc, ccc, boot_ci

res = {}
for item in ITEMS:
    df = load_crosscheck("data/crosscheck", item)
    r = {}
    t = run_profile(df, "TP", "ridge", seed=0)
    pid, y = t.pid.to_numpy(), t.y.to_numpy(float)
    for k in ["L1", "L2", "L3"]:
        p = t[k].to_numpy(float)
        r[f"TP_pooled_ccc_{k}"] = ccc(y, p)
        r[f"TP_within_ccc_{k}"] = within_ccc(pid, y, p)
        r[f"TP_mae_{k}"] = float(np.mean(np.abs(y - p)))
    r["TP_pooled_ccc_L1_minus_L2_ci"] = boot_ci(pid, lambda ix: ccc(y[ix], t.L1.to_numpy(float)[ix]) - ccc(y[ix], t.L2.to_numpy(float)[ix]), 1000, 0)
    r2 = []
    for s in range(3):
        u = run_profile(df, "SW", "ridge", seed=s)
        up, uy, u2 = u.pid.to_numpy(), u.y.to_numpy(float), u.L2.to_numpy(float)
        ci = boot_ci(up, lambda ix: between_ccc(up[ix], uy[ix], u2[ix]), 1000, s)
        r2.append({"between_ccc": between_ccc(up, uy, u2), "ci": ci, "detected": bool(ci[0] > 0)})
    r["SW_nomothetic"] = r2
    r["R2_detected"] = sum(x["detected"] for x in r2) >= 2
    # lag-1 within-person autocorrelation of consecutive EMA responses
    d = df.sort_values(["pid", "date"]).copy()
    d["yc"] = d["y"] - d.groupby("pid")["y"].transform("mean")
    d["prev"] = d.groupby("pid")["yc"].shift(1)
    v = d.dropna(subset=["prev"])
    r["lag1_within_r"] = float(np.corrcoef(v["yc"], v["prev"])[0, 1])
    r["median_gap_days"] = float(d.groupby("pid")["date"].diff().dt.days.median())
    res[item] = r
    print(item, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "SW_nomothetic"}, flush=True)
json.dump(res, open("results/new/crosscheck_extra.json", "w"), indent=1, default=float)
