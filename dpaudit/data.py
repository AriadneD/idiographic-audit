"""Data loading for the digital phenotyping validity audit.

Every dataset is converted to one long table with columns:
    pid       participant identifier
    date      pandas Timestamp
    y         outcome label (float; binary labels are 0/1)
    platform  optional ("ios" / "android" / NaN)
    f_*       sensing features (any number, NaN allowed)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = ["pid", "date", "y"]


def validate(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["pid"] = df["pid"].astype(str)
    df = df.dropna(subset=["y"]).sort_values(["pid", "date"]).reset_index(drop=True)
    if not feature_columns(df):
        raise ValueError("no feature columns found (expected names starting with 'f_')")
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("f_")]


def load_long_csv(path: str | Path) -> pd.DataFrame:
    """Generic loader: a CSV already in the long format described above."""
    return validate(pd.read_csv(path))


def load_globem(root: str | Path, institution: str = "INS-W_2", label: str = "phq4",
                window_days: int = 7, segment: str = ":allday") -> pd.DataFrame:
    """Load one GLOBEM institution-year (PhysioNet credentialed dataset, v1.1).

    Expected layout (per the PhysioNet project page):
        <root>/<institution>/FeatureData/rapids.csv          pid, date, feature columns
        <root>/<institution>/SurveyData/dep_weekly.csv       pid, date, labels
        <root>/<institution>/ParticipantsInfoData/platform.csv

    Labels are weekly and features daily, so each label is paired with the mean of
    each feature over the `window_days` days ending on the label date.

    ASSUMPTIONS TO VERIFY ON THE REAL FILES: the label column name (`label`; falls
    back to 'dep' if absent), the platform column name, and that raw (non _norm,
    non _dis) all-day features are the right default feature set.
    """
    base = Path(root) / institution
    labels = pd.read_csv(base / "SurveyData" / "dep_weekly.csv")

    # Outcome rule: PHQ-4 total; else sum of PHQ-4 subscales; else binary dep.
    cols = list(labels.columns)
    label_used = None
    if label in cols:
        y = pd.to_numeric(labels[label], errors="coerce"); label_used = label
    else:
        sub = [c for c in cols if "phq4" in c.lower() and ("anx" in c.lower() or "dep" in c.lower())]
        if len(sub) == 2:
            y = labels[sub].apply(pd.to_numeric, errors="coerce").sum(axis=1, min_count=2)
            label_used = "+".join(sub)
        elif "dep" in cols:
            y = pd.to_numeric(labels["dep"], errors="coerce").astype(float); label_used = "dep (fallback)"
        else:
            raise ValueError(f"no usable label in dep_weekly.csv; columns: {cols}")
    labels = pd.DataFrame({"pid": labels["pid"].astype(str),
                           "date": pd.to_datetime(labels["date"]), "y": y.astype(float)})
    labels = labels.dropna(subset=["y"]).groupby(["pid", "date"], as_index=False)["y"].mean()

    # Read only the needed columns, in chunks, as float32 (rapids.csv is several hundred MB).
    path = base / "FeatureData" / "rapids.csv"
    header = pd.read_csv(path, nrows=0).columns
    keep = [c for c in header
            if segment in c and "_norm" not in c and "_dis" not in c and c not in ("pid", "date")]
    parts = []
    for ch in pd.read_csv(path, usecols=["pid", "date"] + keep, chunksize=20000, low_memory=False):
        ch["pid"] = ch["pid"].astype(str)
        ch["date"] = pd.to_datetime(ch["date"])
        ch[keep] = ch[keep].apply(pd.to_numeric, errors="coerce").astype("float32")
        parts.append(ch)
    feats = pd.concat(parts, ignore_index=True)
    del parts

    # 7-day window ending on the label date, per person.
    rows = []
    for pid, lab in labels.groupby("pid"):
        f = feats.loc[feats["pid"] == pid, ["date"] + keep].groupby("date").mean().sort_index()
        if f.empty:
            continue
        f = f.asfreq("D")
        roll = f.rolling(window_days, min_periods=1).mean()
        agg = roll.reindex(lab["date"].values)
        agg.insert(0, "y", lab["y"].values)
        agg.insert(0, "pid", pid)
        rows.append(agg.reset_index().rename(columns={"index": "date"}))
    df = pd.concat(rows, ignore_index=True)
    df = df.rename(columns={df.columns[0]: "date"}) if "date" not in df.columns else df

    # Drop features missing in more than 80% of label-weeks.
    keep = [c for c in keep if df[c].notna().mean() > 0.2]
    df = df[["pid", "date", "y"] + keep].rename(columns={c: "f_" + c.replace(":", "__") for c in keep})
    df.attrs["label_used"] = label_used

    plat_path = base / "ParticipantsInfoData" / "platform.csv"
    if plat_path.exists():
        plat = pd.read_csv(plat_path)
        pcol = next((c for c in plat.columns if c != "pid"), None)
        if pcol is not None:
            plat = plat[["pid", pcol]].rename(columns={pcol: "platform"})
            plat["platform"] = plat["platform"].astype(str).str.lower()
            plat["pid"] = plat["pid"].astype(str)
            df = df.merge(plat.drop_duplicates("pid"), on="pid", how="left")
    out = validate(df)
    out.attrs["label_used"] = label_used
    return out


def shuffle_days_within_person(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Control condition: permute each person's feature rows across their own days.

    Labels, dates and each person's feature distribution are unchanged; only the
    link between a specific day's sensing and that day's label is broken. A
    predictor that truly tracks day-to-day state should get worse on this
    version. Write it to disk and rerun any external (e.g., LLM agent) system on it.
    """
    rng = np.random.default_rng(seed)
    out = df.copy()
    fcols = feature_columns(df)
    for _, idx in out.groupby("pid").groups.items():
        idx = np.asarray(idx)
        out.loc[idx, fcols] = out.loc[rng.permutation(idx), fcols].to_numpy()
    return out
