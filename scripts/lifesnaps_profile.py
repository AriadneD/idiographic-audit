#!/usr/bin/env python3
"""Validity profile on LifeSnaps. Runs on the data owner's machine; writes summary JSON only."""
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd
from dpaudit.profile import evaluate_profile, run_profile

MOODS = ["ALERT", "HAPPY", "NEUTRAL", "RESTED/RELAXED", "SAD", "TENSE/ANXIOUS", "TIRED"]
SAME = ["nightly_temperature", "nremhr", "rmssd", "spo2", "full_sleep_breathing_rate", "sleep_duration",
        "minutesToFallAsleep", "minutesAsleep", "minutesAwake", "minutesAfterWakeup", "sleep_efficiency",
        "sleep_deep_ratio", "sleep_wake_ratio", "sleep_light_ratio", "sleep_rem_ratio"]
PREV = ["stress_score", "sleep_points_percentage", "exertion_points_percentage", "responsiveness_points_percentage",
        "daily_temperature_variation", "calories", "filteredDemographicVO2Max", "distance", "bpm",
        "lightly_active_minutes", "moderately_active_minutes", "very_active_minutes", "sedentary_minutes", "scl_avg",
        "resting_hr", "steps", "minutes_in_default_zone_1", "minutes_below_default_zone_1",
        "minutes_in_default_zone_2", "minutes_in_default_zone_3"]
DAILY = {"tired": "TIRED", "rested": "RESTED/RELAXED", "tense": "TENSE/ANXIOUS", "sad": "SAD", "happy": "HAPPY"}


def daily_features(root):
    d = pd.read_csv(Path(root) / "csv_rais_anonymized" / "daily_fitbit_sema_df_unprocessed.csv", low_memory=False)
    d["pid"] = d["id"].astype(str); d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    d = d.sort_values(["pid", "date"]).drop_duplicates(["pid", "date"])
    num = lambda c: pd.to_numeric(d[c], errors="coerce")  # noqa: E731
    f = pd.DataFrame({"pid": d["pid"], "date": d["date"]})
    for c in SAME:
        f["f_" + c] = num(c)
    # previous calendar day, within participant
    prev = pd.DataFrame({"pid": d["pid"], "date": d["date"] + pd.Timedelta(days=1)})
    for c in PREV:
        prev["f_prev_" + c] = num(c)
    f = f.merge(prev, on=["pid", "date"], how="left")
    moods = d[["pid", "date"] + MOODS].copy()
    for c in MOODS:
        moods[c] = pd.to_numeric(moods[c], errors="coerce").fillna(0)
    return f, moods


def build(root, outcome):
    f, moods = daily_features(root)
    if outcome in DAILY:
        col = DAILY[outcome]
        tot = moods[MOODS].sum(axis=1)
        y = pd.DataFrame({"pid": moods["pid"], "date": moods["date"], "y": moods[col] / tot.where(tot > 0),
                          "event": (moods[col] >= 1).astype(float)})
        df = f.merge(y.dropna(subset=["y"]), on=["pid", "date"])
        low = lambda v: v > 0  # noqa: E731  (reported at least once <=> share > 0)
    elif outcome == "sleep_check":
        df = f.dropna(subset=["f_minutesAsleep"]).rename(columns={"f_minutesAsleep": "y"})
        df = df.drop(columns=["f_sleep_duration", "f_sleep_efficiency"], errors="ignore") if False else df
        thr = df["y"].quantile(0.25); low = lambda v: v <= thr  # noqa: E731
    else:
        fname, col = {"panas_na": ("panas", "negative_affect_score"), "panas_pa": ("panas", "positive_affect_score"),
                      "stai": ("stai", "stai_stress")}[outcome]
        s = pd.read_csv(Path(root) / "scored_surveys" / f"{fname}.csv")
        s = pd.DataFrame({"pid": s["user_id"].astype(str), "date": pd.to_datetime(s["submitdate"]).dt.tz_localize(None).dt.normalize(),
                          "y": pd.to_numeric(s[col], errors="coerce")}).dropna().groupby(["pid", "date"], as_index=False).mean()
        fc = [c for c in f.columns if c.startswith("f_")]
        rows = []
        for pid, lab in s.groupby("pid"):
            g = f[f.pid == pid].set_index("date")[fc].sort_index()
            if g.empty:
                continue
            g = g.asfreq("D").rolling(7, min_periods=1).mean().reindex(lab["date"].values)
            g.insert(0, "y", lab["y"].values); g.insert(0, "pid", pid)
            rows.append(g.reset_index().rename(columns={"index": "date"}))
        df = pd.concat(rows, ignore_index=True)
        thr = df["y"].quantile(0.75); low = lambda v: v >= thr  # noqa: E731
    fc = [c for c in df.columns if c.startswith("f_")]
    keep = [c for c in fc if df[c].notna().mean() > 0.2]  # drop features missing on >80% of rows
    df = df[["pid", "date", "y"] + keep].dropna(subset=["y"]).reset_index(drop=True)
    return df, low, len(fc) - len(keep)


ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--jobs", required=True); ap.add_argument("--budget", type=float, default=140)
ap.add_argument("--worker", type=int, default=0); ap.add_argument("--nworkers", type=int, default=1)
a = ap.parse_args()
t0 = time.time(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); cache = {}
jobs = [l.split() for l in open(a.jobs) if l.strip()]
for k, (outcome, split, learner, seed) in enumerate(jobs):
    if k % a.nworkers != a.worker:
        continue
    fo = out / f"lifesnaps_{outcome}_{split}_{learner}_s{seed}.json"
    if fo.exists() or time.time() - t0 > a.budget:
        continue
    if outcome not in cache:
        cache[outcome] = build(a.root, outcome)
    df, low, dropped = cache[outcome]
    t = run_profile(df, split, learner, seed=int(seed))
    res = evaluate_profile(t, low, B=1000, seed=int(seed))
    res.update(source="lifesnaps", outcome=outcome, split=split, learner=learner, seed=int(seed),
               n_features=int(sum(c.startswith("f_") for c in df.columns)), features_dropped=int(dropped))
    fo.write_text(json.dumps(res, indent=1, default=float))
    print("done", outcome, split, learner, seed, round(time.time() - t0), flush=True)
left = sum(1 for j in jobs if not (out / f"lifesnaps_{j[0]}_{j[1]}_{j[2]}_s{j[3]}.json").exists())
print("LEFT", left)
