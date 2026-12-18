#!/usr/bin/env python3
"""CrossCheck validity profile with both learners (ridge, random forest), both splits, 3 seeds, full evaluation."""
import json, sys, warnings
from pathlib import Path
import pandas as pd
warnings.filterwarnings("ignore"); sys.path.insert(0, ".")
import extra_metrics as em
from dpaudit.profile import run_profile, evaluate_profile
item, learner, split, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
out = Path("results/cc_profile"); out.mkdir(parents=True, exist_ok=True)
f = out / f"crosscheck_{item}_{learner}_{split}_s{seed}.json"
if f.exists(): sys.exit(0)
df, low = em.load("crosscheck", item, "data/crosscheck", ".")
df = df.dropna(subset=["y"])
t = run_profile(df, split, learner, seed=seed)
res = evaluate_profile(t, low, B=1000, seed=seed)
res.update({"item": item, "learner": learner, "split": split, "seed": seed})
f.write_text(json.dumps(res, indent=1, default=float)); print(f.name, flush=True)
