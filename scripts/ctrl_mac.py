#!/usr/bin/env python3
"""Mac-side runner for ctrl_profile (GLOBEM from the per-cohort cache, LifeSnaps via extra_metrics). Summaries only."""
import os
import json, pickle, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore"); sys.path.insert(0, ".")
import ctrl_profile as cp
out = Path(os.environ.get("OUT_DIR", "results")) / "ctrl"; out.mkdir(exist_ok=True)
jobs = [l.split() for l in open(sys.argv[1]) if l.strip()]
import time; t0 = time.time(); cache = {}
for source, outcome, split, seed in jobs:
    fn = out / f"{source}_{outcome}_{split}_s{seed}.json"
    if fn.exists(): continue
    if time.time() - t0 > float(sys.argv[2] if len(sys.argv) > 2 else 150): break
    if source == "lifesnaps":
        import extra_metrics as em
        if outcome not in cache: cache[outcome] = em.load("lifesnaps", outcome, str(Path(os.environ.get("LIFESNAPS_DIR", "data/lifesnaps"))), ".")[0]
        df, block = cache[outcome], 7
    else:
        inst, oc = outcome.split(":")
        d = pickle.load(open(Path(os.environ.get("GLOBEM_CACHE", "data/globem_cache")) / f"{inst}.pkl", "rb"))
        f = [c for c in d.columns if c.startswith("f_")]
        df, block = d[["pid", "date"] + f].assign(y=d[f"y_{oc}"]), 28
    df = df.dropna(subset=["y"])
    r = cp.evaluate(cp.run(df, split, int(seed), block), 1000, int(seed))
    r.update(source=source, outcome=outcome, split=split, seed=int(seed), block_days=block)
    fn.write_text(json.dumps(r, indent=1, default=float)); print(fn.name, r["R1_day"], r["R1_block"], r["R3_fair"], flush=True)
print("left", sum(1 for j in jobs if not (out / f"{j[0]}_{j[1]}_{j[2]}_s{j[3]}.json").exists()))
