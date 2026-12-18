"""CrossCheck (public smartphone arm) loader for the validity profile.

One row per EMA response (items scored 0-3, collected every 2-3 days, asking about recent days).
Features: every daily sensing feature (activity, audio, calls, SMS, light, location, unlock, inferred sleep),
averaged over the 3 calendar days ending on the EMA day. Data-quality columns and EMA response time are excluded.
Participant id: study_id (the study participant). Rows with study_id -1 (not linked to a participant) are dropped.
A participant can have several eureka_id device records; rows for the same participant and day are averaged.
"""
from pathlib import Path
import pandas as pd

ITEMS = ["CALM", "DEPRESSED", "HARM", "HOPEFUL", "SEEING_THINGS", "SLEEPING", "SOCIAL", "STRESSED", "THINK", "VOICES"]


def load_crosscheck(root, item, window_days=3):
    d = pd.read_csv(Path(root) / "daily.csv", low_memory=False)
    d = d[d["study_id"] != -1].copy()
    d["date"] = pd.to_datetime(d["day"].astype(int).astype(str), format="%Y%m%d")
    drop = {"study_id", "eureka_id", "day", "date"} | {c for c in d.columns if c.startswith("ema_") or c.startswith("quality_")}
    feats = [c for c in d.columns if c not in drop]
    d = d.groupby(["study_id", "date"], as_index=False)[feats + [f"ema_{item}"]].mean()
    d = d.sort_values(["study_id", "date"])
    rolled = (d.set_index("date").groupby("study_id")[feats]
              .rolling(f"{window_days}D", min_periods=1).mean().reset_index())
    rolled.columns = ["pid", "date"] + [f"f_{c}" for c in feats]
    y = d[["study_id", "date", f"ema_{item}"]].rename(columns={"study_id": "pid", f"ema_{item}": "y"})
    out = rolled.merge(y, on=["pid", "date"], how="inner").dropna(subset=["y"])
    out["pid"] = out["pid"].astype(str)
    return out.sort_values(["pid", "date"]).reset_index(drop=True)
