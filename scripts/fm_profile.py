#!/usr/bin/env python3
import json, sys, warnings, pandas as pd
from pathlib import Path
warnings.filterwarnings("ignore"); sys.path.insert(0, ".")
import extra_metrics as em
from dpaudit.profile import run_profile, evaluate_profile
source, outcome, root, embp, split, seed = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6])
out = Path("results/fm"); out.mkdir(parents=True, exist_ok=True)
fn = out / f"{source}_{outcome}_{split}_s{seed}.json"
if fn.exists(): sys.exit(0)
od, low = em.load(source, outcome, root, ".")
od = od.dropna(subset=["y"])[["pid", "date", "y"]]
df = pd.read_pickle(embp).drop(columns=["y"], errors="ignore").merge(od, on=["pid", "date"], how="inner")
df = df[["pid", "date", "y"] + [c for c in df.columns if c.startswith("f_")]]
r = evaluate_profile(run_profile(df, split, "ridge", seed=seed), low, B=1000, seed=seed)
r.update(source=source, outcome=outcome, split=split, seed=seed, model="chronos-2")
fn.write_text(json.dumps(r, indent=1, default=float)); print(fn.name, r["L2_within_CCC"], r["R1_within_detected"], r["R2_between_detected"], flush=True)
