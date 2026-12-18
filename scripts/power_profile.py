#!/usr/bin/env python3
"""Power analysis for the within-person reading (R1), by simulation.

Cohorts mimic each real dataset's shape: participants, observations per participant, label ICC,
lag-1 autocorrelation. A known within-person signal is planted at several strengths; each strength is
simulated `reps` times with the primary learner (ridge) and subject-wise split. Output: detection rate of
R1 and the median measured within-person CCC at each strength.
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from dpaudit.profile import evaluate_profile, run_profile
from dpaudit.simulate import simulate

SHAPES = {  # n_people, n_obs, label ICC, AR(1)
    "globem_like": dict(n_people=180, n_days=10, label_icc=0.65, ar1=0.15),
    "globem_pooled": dict(n_people=695, n_days=10, label_icc=0.65, ar1=0.15),
    "pmdata_like": dict(n_people=16, n_days=105, label_icc=0.25, ar1=0.30),
}
ap = argparse.ArgumentParser()
ap.add_argument("--shape", required=True); ap.add_argument("--signal", type=float, required=True)
ap.add_argument("--rep", type=int, required=True); ap.add_argument("--split", default="SW")
ap.add_argument("--out", required=True)
a = ap.parse_args()
d = simulate(**SHAPES[a.shape], within_signal=a.signal, missing_rate=0.15, n_features=12, seed=1000 + a.rep)
d = d.drop(columns=["platform"])
thr = np.quantile(d["y"], 0.75)
t = run_profile(d, a.split, "ridge", seed=a.rep)
r = evaluate_profile(t, lambda y: y >= thr, B=300, seed=a.rep)
res = {"shape": a.shape, "signal": a.signal, "rep": a.rep, "split": a.split,
       "R1": r["R1_within_detected"], "L2_within_CCC": r["L2_within_CCC"], "C_within_CCC": r["C_within_CCC"]}
Path(a.out).mkdir(parents=True, exist_ok=True)
(Path(a.out) / f"{a.shape}_{a.split}_{a.signal}_{a.rep}.json").write_text(json.dumps(res, default=float))
