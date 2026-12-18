"""Evaluation-science diagnostics: reliability, variance structure, change signal, detectability."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .audit import icc1


def _boot_people(df, fn, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    pids = df["pid"].unique()
    groups = {p: g for p, g in df.groupby("pid")}
    vals = []
    for _ in range(B):
        pick = rng.choice(pids, len(pids), replace=True)
        d = pd.concat([groups[p].assign(pid=f"{p}#{i}") for i, p in enumerate(pick)], ignore_index=True)
        v = fn(d)
        if np.isfinite(v):
            vals.append(v)
    return np.asarray(vals)


def variance_structure(df) -> dict:
    d = df[["pid", "y"]].dropna()
    pm = d.groupby("pid")["y"].transform("mean")
    return {"sd_total": float(d["y"].std()),
            "sd_between": float(d.groupby("pid")["y"].mean().std()),
            "sd_within": float((d["y"] - pm).std())}


def lag1_within(df) -> float:
    """Correlation of consecutive person-centered labels: how much week-to-week deviation persists."""
    d = df.sort_values(["pid", "date"])[["pid", "y"]].dropna().copy()
    d["c"] = d["y"] - d.groupby("pid")["y"].transform("mean")
    d["c_next"] = d.groupby("pid")["c"].shift(-1)
    d = d.dropna()
    if len(d) < 10 or d["c"].std() == 0:
        return float("nan")
    return float(np.corrcoef(d["c"], d["c_next"])[0, 1])


def label_validity(df, B=1000, seed=0) -> dict:
    out = {"label_icc": icc1(df["y"], df["pid"]), **variance_structure(df), "lag1_within_r": lag1_within(df)}
    ic = _boot_people(df, lambda d: icc1(d["y"], d["pid"]), B, seed)
    lg = _boot_people(df, lag1_within, B, seed)
    out["label_icc_lo"], out["label_icc_hi"] = float(np.percentile(ic, 2.5)), float(np.percentile(ic, 97.5))
    out["lag1_lo"], out["lag1_hi"] = float(np.percentile(lg, 2.5)), float(np.percentile(lg, 97.5))
    return out


def minimum_detectable_effect(metrics: pd.DataFrame) -> pd.DataFrame:
    """MDE for dMAE: 2.8 x bootstrap SE (80% power, two-sided alpha 0.05); SE from the 95% interval width."""
    m = metrics.copy()
    se = (m["dMAE_hi"] - m["dMAE_lo"]) / 3.92
    m["dMAE_SE"] = se
    m["MDE"] = 2.8 * se
    return m[["predictor", "dMAE_vs_history", "dMAE_SE", "MDE"]]
