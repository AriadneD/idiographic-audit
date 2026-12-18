"""PMData loader (Thambawita et al., 2020; CC BY 4.0; OSF project vx4bk).

Outcome: a PMSys wellness item, self-reported each morning (default: stress, 1-5 scale).
Features for a report on date d, chosen so nothing comes from after the report:
  * sleep ending on d (Fitbit sleep log and sleep score for the night before the report)
  * activity, steps and resting heart rate from d - 1 (the last complete day)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import validate

DAILY_ACTIVITY = ["sedentary_minutes", "lightly_active_minutes",
                  "moderately_active_minutes", "very_active_minutes"]


def _daily_json(path: Path, value_fn=float) -> pd.Series:
    if not path.exists():
        return pd.Series(dtype=float)
    rows = json.load(open(path))
    s = pd.Series({pd.Timestamp(r["dateTime"]).normalize(): value_fn(r["value"]) for r in rows})
    return s[~s.index.duplicated()].sort_index()


def _rhr(v):
    x = v.get("value") if isinstance(v, dict) else v
    return float(x) if x not in (None, 0, 0.0) else np.nan


def _participant(pdir: Path, label: str) -> pd.DataFrame:
    w = pd.read_csv(pdir / "pmsys" / "wellness.csv")
    w["date"] = pd.to_datetime(w["effective_time_frame"], utc=True).dt.tz_localize(None).dt.normalize()
    w["report_hour"] = pd.to_datetime(w["effective_time_frame"], utc=True).dt.hour
    lab = w.groupby("date")[label].mean().rename("y")

    fb = pdir / "fitbit"
    prev = {}  # features from the previous complete day
    for name in DAILY_ACTIVITY:
        prev[name] = _daily_json(fb / f"{name}.json")
    prev["resting_hr"] = _daily_json(fb / "resting_heart_rate.json", _rhr)
    if (fb / "steps.json").exists():
        st = pd.DataFrame(json.load(open(fb / "steps.json")))
        st["date"] = pd.to_datetime(st["dateTime"]).dt.normalize()
        st["value"] = pd.to_numeric(st["value"], errors="coerce")
        prev["steps"] = st.groupby("date")["value"].sum()
    prev_df = pd.DataFrame(prev)
    # non-wear days: a full day of "sedentary" minutes with no steps
    if {"sedentary_minutes", "steps"} <= set(prev_df.columns):
        nonwear = (prev_df["sedentary_minutes"] >= 1440) & (prev_df["steps"].fillna(0) == 0)
        prev_df.loc[nonwear, :] = np.nan
    prev_df.index = prev_df.index + pd.Timedelta(days=1)  # day d-1 -> report on d

    night = pd.DataFrame()
    if (fb / "sleep.json").exists():
        sl = pd.DataFrame(json.load(open(fb / "sleep.json")))
        if not sl.empty:
            if "mainSleep" in sl.columns:
                sl = sl[sl["mainSleep"].astype(bool)]
            sl["date"] = pd.to_datetime(sl["dateOfSleep"]).dt.normalize()
            start = pd.to_datetime(sl["startTime"], format="mixed")
            # bedtime in hours relative to midnight (e.g., 23:30 -> -0.5, 00:30 -> 0.5)
            h = start.dt.hour + start.dt.minute / 60
            sl["bedtime_h"] = np.where(h > 12, h - 24, h)
            night = sl.groupby("date").agg(minutes_asleep=("minutesAsleep", "sum"),
                                           time_in_bed=("timeInBed", "sum"),
                                           sleep_efficiency=("efficiency", "mean"),
                                           bedtime_h=("bedtime_h", "first"))
    if (fb / "sleep_score.csv").exists():
        ss = pd.read_csv(fb / "sleep_score.csv")
        ss["date"] = pd.to_datetime(ss["timestamp"], utc=True).dt.tz_localize(None).dt.normalize()
        ss = ss.groupby("date")[["overall_score", "deep_sleep_in_minutes", "restlessness"]].mean()
        night = night.join(ss, how="outer") if not night.empty else ss

    feats = prev_df.join(night, how="outer")
    feats.columns = ["f_" + c for c in feats.columns]
    df = lab.to_frame().join(feats, how="left").reset_index().rename(columns={"index": "date"})
    df["pid"] = pdir.name
    return df


def load_pmdata(root: str | Path, label: str = "stress") -> pd.DataFrame:
    root = Path(root)
    parts = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("p"))
    df = pd.concat([_participant(p, label) for p in parts], ignore_index=True)
    return validate(df)
