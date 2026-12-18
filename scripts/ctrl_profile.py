#!/usr/bin/env python3
"""Rule R3 against a fair history model, and a within-block shuffled control.

For one dataset/outcome/split/seed (ridge), fit on the same rows:
  L2 sensing; L3 sensing + history columns; H history columns only (ridge);
  C  day-shuffled control (permute each person's feature rows across all their days);
  CB within-block shuffled control (permute feature rows only inside consecutive blocks of
     BLOCK calendar days per person, so trends longer than a block stay aligned with labels).
Readings: R1-day = L2 within CCC and (L2 - CB) within CCC both have 95% lower bound > 0.
          R3     = (L3 - H) within CCC lower bound > 0, or (H - L3) MAE lower bound > 0.
"""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore"); sys.path.insert(0, ".")
from dpaudit.audit import add_history
from dpaudit.data import feature_columns, shuffle_days_within_person
from dpaudit.profile import (MIN_HISTORY, HIST_COLS, learners, _split_indices, _fit_predict,
                             within_ccc, boot_ci)

def shuffle_within_blocks(df, block_days, seed):
    rng = np.random.default_rng(seed); out = df.copy(); f = feature_columns(df)
    start = out.groupby("pid")["date"].transform("min")
    blk = ((pd.to_datetime(out["date"]) - pd.to_datetime(start)).dt.days // block_days).to_numpy()
    for _, idx in out.groupby([out["pid"], blk]).groups.items():
        idx = np.asarray(idx)
        if len(idx) > 1:
            out.loc[idx, f] = out.loc[rng.permutation(idx), f].to_numpy()
    return out

def run(df, split, seed, block_days, learner="ridge"):
    df = df.reset_index(drop=True)
    d = add_history(df); d = d[d["n_prior"] >= MIN_HISTORY].reset_index(drop=True)
    f = feature_columns(df)
    def aligned(sh):
        sh = add_history(sh).set_index(["pid", "date"])
        return sh.loc[pd.MultiIndex.from_frame(d[["pid", "date"]]), f].reset_index(drop=True)
    C = aligned(shuffle_days_within_person(df, seed=seed + 1))
    CB = aligned(shuffle_within_blocks(df, block_days, seed=seed + 11))
    est, grid = learners()[learner]
    out = {k: np.full(len(d), np.nan) for k in ["L2", "L3", "H", "C", "CB"]}
    for tr, te in _split_indices(d, split, seed):
        a, b = d.iloc[tr], d.iloc[te]; g = a["pid"].to_numpy(); y = a["y"].to_numpy()
        out["L2"][te] = _fit_predict(est, grid, a[f], y, g, b[f], seed)
        out["L3"][te] = _fit_predict(est, grid, a[f + HIST_COLS], y, g, b[f + HIST_COLS], seed)
        out["H"][te] = _fit_predict(est, grid, a[HIST_COLS], y, g, b[HIST_COLS], seed)
        out["C"][te] = _fit_predict(est, grid, C.iloc[tr], y, g, C.iloc[te], seed)
        out["CB"][te] = _fit_predict(est, grid, CB.iloc[tr], y, g, CB.iloc[te], seed)
    t = d[["pid", "date", "y"]].copy(); t["L1"] = d["pm_hist"].to_numpy()
    for k, v in out.items(): t[k] = v
    return t.dropna().reset_index(drop=True)

def evaluate(t, B, seed):
    pid, y = t["pid"].to_numpy(), t["y"].to_numpy(float); P = {k: t[k].to_numpy(float) for k in ["L1","L2","L3","H","C","CB"]}
    w = lambda k, ix: within_ccc(pid[ix], y[ix], P[k][ix])
    r = {"n_rows": len(t), "n_participants": int(t["pid"].nunique())}
    allix = np.arange(len(t))
    for k in P: r[f"{k}_within_CCC"] = w(k, allix); r[f"{k}_MAE"] = float(np.abs(P[k]-y).mean())
    r["L2_within_ci"] = boot_ci(pid, lambda ix: w("L2", ix), B, seed)
    r["L2_minus_C_ci"] = boot_ci(pid, lambda ix: w("L2", ix) - w("C", ix), B, seed)
    r["L2_minus_CB_ci"] = boot_ci(pid, lambda ix: w("L2", ix) - w("CB", ix), B, seed)
    r["L3_minus_H_within_ci"] = boot_ci(pid, lambda ix: w("L3", ix) - w("H", ix), B, seed)
    r["H_minus_L3_MAE_ci"] = boot_ci(pid, lambda ix: np.abs(P["H"][ix]-y[ix]).mean() - np.abs(P["L3"][ix]-y[ix]).mean(), B, seed)
    r["L3_minus_L1_within_ci"] = boot_ci(pid, lambda ix: w("L3", ix) - w("L1", ix), B, seed)
    lo = lambda ci: ci[0] if np.isfinite(ci[0]) else np.nan
    r["R1_day"] = bool(lo(r["L2_within_ci"]) > 0 and lo(r["L2_minus_C_ci"]) > 0)
    r["R1_block"] = bool(lo(r["L2_within_ci"]) > 0 and lo(r["L2_minus_CB_ci"]) > 0)
    r["R3_fair"] = bool(lo(r["L3_minus_H_within_ci"]) > 0 or lo(r["H_minus_L3_MAE_ci"]) > 0)
    return r

if __name__ == "__main__":
    import extra_metrics as em
    source, outcome, split, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    root, block, B = sys.argv[5], int(sys.argv[6]), int(sys.argv[7]) if len(sys.argv) > 7 else 1000
    outdir = Path(sys.argv[8] if len(sys.argv) > 8 else "results/ctrl"); outdir.mkdir(parents=True, exist_ok=True)
    fn = outdir / f"{source}_{outcome}_{split}_s{seed}.json"
    if fn.exists(): sys.exit(0)
    df, low = em.load(source, outcome, root, ".")
    df = df.dropna(subset=["y"])
    r = evaluate(run(df, split, seed, block), B, seed)
    r.update(source=source, outcome=outcome, split=split, seed=seed, block_days=block)
    fn.write_text(json.dumps(r, indent=1, default=float)); print(fn.name, r["R1_day"], r["R1_block"], r["R3_fair"], flush=True)
