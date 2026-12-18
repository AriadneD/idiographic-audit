#!/usr/bin/env python3
"""Pipeline-sensitivity readings (ridge profile): CrossCheck aggregation window, sensor-family subsets, label cutoffs.
Usage: sens.py SOURCE OUTCOME VARIANT SPLIT SEED ROOT OUTDIR"""
import json, sys, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore"); sys.path.insert(0, ".")
import extra_metrics as em
from dpaudit.profile import run_profile, evaluate_profile
FAM = {"pmdata": {"activity": ["f_sedentary_minutes", "f_lightly_active_minutes", "f_moderately_active_minutes", "f_very_active_minutes", "f_steps"],
                  "sleep": ["f_minutes_asleep", "f_time_in_bed", "f_sleep_efficiency", "f_bedtime_h", "f_overall_score", "f_deep_sleep_in_minutes", "f_restlessness"],
                  "heart": ["f_resting_hr"]}}
source, outcome, variant, split, seed, root, outdir = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6], Path(sys.argv[7])
outdir.mkdir(parents=True, exist_ok=True); fn = outdir / f"{source}_{outcome}_{variant}_{split}_s{seed}.json"
if fn.exists(): sys.exit(0)
df, low = em.load(source, outcome, root, ".")
if variant.startswith("win"):
    from dpaudit.crosscheck import load_crosscheck
    df = load_crosscheck(root, outcome, window_days=int(variant[3:]))
elif variant.startswith("fam_"):
    keep = FAM[source][variant[4:]]
    df = df[["pid", "date", "y"] + keep]
df = df.dropna(subset=["y"])
r = evaluate_profile(run_profile(df, split, "ridge", seed=seed), low, B=1000, seed=seed)
keep = {k: r[k] for k in ["n_rows", "n_participants", "L2_within_CCC", "L2_within_CCC_ci", "L2_minus_C_within_ci", "L2_between_CCC",
                          "R1_within_detected", "R2_between_detected", "L2_CCC"]}
keep.update(source=source, outcome=outcome, variant=variant, split=split, seed=seed)
fn.write_text(json.dumps(keep, indent=1, default=float)); print(fn.name, round(r["L2_within_CCC"], 3), r["R1_within_detected"], flush=True)
