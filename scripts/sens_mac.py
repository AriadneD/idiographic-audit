#!/usr/bin/env python3
"""Mac-side, resumable sensitivity readings (ridge profile; summaries only).
LifeSnaps sensor-family subsets and GLOBEM PHQ-4 label cutoffs. Usage: sens_mac.py JOBS SECONDS"""
import os
import json, pickle, sys, time, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore"); sys.path.insert(0, ".")
from dpaudit.profile import run_profile, evaluate_profile
OUT = Path(os.environ.get("OUT_DIR", "results")) / "sens"; OUT.mkdir(parents=True, exist_ok=True)
LS = {"sleep": ["f_sleep_duration", "f_minutesToFallAsleep", "f_minutesAsleep", "f_minutesAwake", "f_minutesAfterWakeup", "f_sleep_efficiency",
                "f_sleep_deep_ratio", "f_sleep_wake_ratio", "f_sleep_light_ratio", "f_sleep_rem_ratio", "f_prev_sleep_points_percentage"],
      "activity": ["f_prev_calories", "f_prev_distance", "f_prev_steps", "f_prev_lightly_active_minutes", "f_prev_moderately_active_minutes",
                   "f_prev_very_active_minutes", "f_prev_sedentary_minutes", "f_prev_exertion_points_percentage", "f_prev_minutes_in_default_zone_1",
                   "f_prev_minutes_below_default_zone_1", "f_prev_minutes_in_default_zone_2", "f_prev_minutes_in_default_zone_3"],
      "physiology": ["f_nremhr", "f_rmssd", "f_spo2", "f_full_sleep_breathing_rate", "f_nightly_temperature", "f_prev_daily_temperature_variation",
                     "f_prev_bpm", "f_prev_resting_hr", "f_prev_responsiveness_points_percentage"]}
t0 = time.time(); budget = float(sys.argv[2]); cache = {}
for source, outcome, variant, split, seed in [l.split() for l in open(sys.argv[1]) if l.strip()]:
    fn = OUT / f"{source}_{outcome}_{variant}_{split}_s{seed}.json"
    if fn.exists(): continue
    if time.time() - t0 > budget: break
    if source == "lifesnaps":
        import extra_metrics as em
        if outcome not in cache: cache[outcome] = em.load("lifesnaps", outcome, str(Path(os.environ.get("LIFESNAPS_DIR", "data/lifesnaps"))), ".")
        df, low = cache[outcome]; df = df[["pid", "date", "y"] + LS[variant[4:]]]
    else:
        d = pickle.load(open(Path(os.environ.get("GLOBEM_CACHE", "data/globem_cache")) / f"{outcome}.pkl", "rb"))
        f = [c for c in d.columns if c.startswith("f_")]
        y = d["y_phq4"] if variant == "phq4_score" else (d["y_phq4"] >= int(variant.split("ge")[1])).astype(float).where(d["y_phq4"].notna())
        df = d[["pid", "date"] + f].assign(y=y); low = lambda v: v >= np.nanmedian(v)  # noqa: E731
    df = df.dropna(subset=["y"])
    r = evaluate_profile(run_profile(df, split, "ridge", seed=int(seed)), low, B=1000, seed=int(seed))
    keep = {k: r[k] for k in ["n_rows", "n_participants", "L2_within_CCC", "L2_within_CCC_ci", "L2_minus_C_within_ci", "L2_between_CCC",
                              "R1_within_detected", "R2_between_detected", "L2_CCC"]}
    keep.update(source=source, outcome=outcome, variant=variant, split=split, seed=int(seed))
    fn.write_text(json.dumps(keep, indent=1, default=float)); print(fn.name, round(r["L2_within_CCC"], 3), r["R1_within_detected"], flush=True)
print("left", sum(1 for l in open(sys.argv[1]) if l.strip() and not (OUT / ("_".join(l.split()[:4]) + f"_s{l.split()[4]}.json")).exists()))
