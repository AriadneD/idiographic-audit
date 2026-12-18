#!/usr/bin/env python3
"""Pooled GLOBEM idiographic analysis (all four cohorts) plus per-cohort R1 p-values.

Runs on the data owner's machine. Participant ids are prefixed with the cohort, so each person keeps
their own mean; within-person CCC removes cohort differences in level. Ridge, profile pipeline.
Outputs only summary statistics.

Usage: globem_pooled.py CACHE_DIR OUT_DIR [B]
"""
import json, os, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dpaudit.profile import run_profile, within_ccc  # noqa: E402

cache, out, B = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 1000
(out / "tables").mkdir(parents=True, exist_ok=True)
INST = ["INS-W_1", "INS-W_2", "INS-W_3", "INS-W_4"]
raw = {i: pickle.load(open(cache / f"{i}.pkl", "rb")) for i in INST}
fcols = sorted(set.intersection(*[{c for c in d.columns if c not in ("pid", "date") and not c.startswith("y_")} for d in raw.values()]))


def frame(insts, outc):
    parts = []
    for i in insts:
        d = raw[i]
        if d[f"y_{outc}"].notna().sum() == 0:
            continue
        parts.append(d[["pid", "date"] + fcols].assign(pid=i + ":" + d["pid"].astype(str), y=d[f"y_{outc}"]))
    return pd.concat(parts, ignore_index=True).dropna(subset=["y"]) if parts else None


def table(name, insts, outc, split, s):
    f = out / "tables" / f"{name}_{outc}_{split}_s{s}.pkl"
    if not f.exists():
        df = frame(insts, outc)
        if df is None or df["y"].nunique() < 2:
            return None
        run_profile(df, split, "ridge", seed=s)[["pid", "y", "L2", "C"]].to_pickle(f)
        print("fit", name, outc, split, s, flush=True)
    return pd.read_pickle(f)


def boot(ts, B, seed=0):
    """Participant bootstrap (same draw for all seeds). Returns per-seed point, pooled draws of within and margin."""
    pids = np.array(sorted(set().union(*[set(t.pid) for t in ts])))
    idx = [{p: np.flatnonzero(t.pid.to_numpy() == p) for p in pids} for t in ts]
    rng = np.random.default_rng(seed)

    def one(pick):
        w, m = [], []
        for t, ix in zip(ts, idx):
            r = np.concatenate([ix[p] for p in pick]) if pick is not None else np.arange(len(t))
            pid, y = t.pid.to_numpy()[r], t.y.to_numpy(float)[r]
            a = within_ccc(pid, y, t.L2.to_numpy(float)[r]); c = within_ccc(pid, y, t.C.to_numpy(float)[r])
            w.append(a); m.append(a - c)
        return w, m
    w0, m0 = one(None)
    W, M = [], []
    for _ in range(B):
        w, m = one(pids[rng.integers(0, len(pids), len(pids))]); W.append(w); M.append(m)
    return np.array(w0), np.array(m0), np.array(W), np.array(M), len(pids)


res = {"B": B, "n_features": len(fcols), "pooled": {}, "cohort_r1": {}}
for outc in ["anx", "dep", "phq4"]:
    for split in ["TP", "SW"]:
        ts = [table("pooled", INST, outc, split, s) for s in range(3)]
        w0, m0, W, M, n = boot(ts, B)
        Wp = np.nanmean(W, axis=1)  # pooled over seeds
        res["pooled"][f"{outc}_{split}"] = {
            "n_participants": n, "within_ccc_per_seed": w0.tolist(), "within_ccc": float(np.mean(w0)),
            "ci95": np.nanpercentile(Wp, [2.5, 97.5]).tolist(), "upper_one_sided_95": float(np.nanpercentile(Wp, 95)),
            "per_seed_ci": [np.nanpercentile(W[:, s], [2.5, 97.5]).tolist() for s in range(3)],
            "margin_per_seed_ci": [np.nanpercentile(M[:, s], [2.5, 97.5]).tolist() for s in range(3)],
            "r1_seeds": int(sum(np.nanpercentile(W[:, s], 2.5) > 0 and np.nanpercentile(M[:, s], 2.5) > 0 for s in range(3)))}
        print("pooled", outc, split, res["pooled"][f"{outc}_{split}"]["within_ccc"], res["pooled"][f"{outc}_{split}"]["ci95"], flush=True)
        for inst in INST:
            ts = [table(inst, [inst], outc, split, s) for s in range(3)]
            if any(t is None for t in ts):
                continue
            w0, m0, W, M, n = boot(ts, B)
            for s in range(3):
                pw = float(np.mean(W[:, s][np.isfinite(W[:, s])] <= 0)); pm = float(np.mean(M[:, s][np.isfinite(M[:, s])] <= 0))
                res["cohort_r1"][f"{inst}_{outc}_{split}_s{s}"] = {"within_ccc": float(w0[s]), "margin": float(m0[s]),
                                                                  "p_within": pw, "p_margin": pm, "p_r1": max(pw, pm), "n": n}
        (out / "globem_pooled.json").write_text(json.dumps(res, indent=1, default=float))
print("DONE")
