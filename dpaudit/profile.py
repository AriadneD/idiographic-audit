"""Validity profile test: between- vs within-person signal, ladder of predictors."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from .audit import add_history
from .data import feature_columns, shuffle_days_within_person
from .learners import fit_tuned

MIN_HISTORY = 3
HIST_COLS = ["pm_hist", "last_y", "n_prior"]


def learners():
    return {
        "ridge": (make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                                Ridge()), {"ridge__alpha": np.logspace(-2, 4, 7)}),
        "forest": (Pipeline([("imp", SimpleImputer(strategy="median")),
                             ("m", RandomForestRegressor(n_estimators=150, n_jobs=int(__import__("os").environ.get("RF_JOBS", "1")), random_state=0))]),
                   {"m__min_samples_leaf": [5, 20]}),
    }


# ---------------------------------------------------------------- metrics
def ccc(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    if len(y) < 3:
        return np.nan
    my, mp, vy, vp = y.mean(), p.mean(), y.var(), p.var()
    d = vy + vp + (my - mp) ** 2
    return float(2 * ((y - my) * (p - mp)).mean() / d) if d > 0 else np.nan


def between_ccc(pid, y, p):
    t = pd.DataFrame({"pid": pid, "y": y, "p": p}).groupby("pid").mean()
    return ccc(t["y"], t["p"])


def within_ccc(pid, y, p):
    t = pd.DataFrame({"pid": pid, "y": y, "p": p})
    g = t.groupby("pid")
    return ccc(t["y"] - g["y"].transform("mean"), t["p"] - g["p"].transform("mean"))


def subject_level(pid, low, score, cut):
    rows = []
    t = pd.DataFrame({"pid": pid, "low": low, "s": score})
    for _, g in t.groupby("pid"):
        if g["low"].sum() >= 2 and (1 - g["low"]).sum() >= 2:
            pred = (g["s"] >= cut).astype(int)
            rows.append({"auroc": roc_auc_score(g["low"], g["s"]),
                         "auprc": average_precision_score(g["low"], g["s"]),
                         "macro_f1": f1_score(g["low"], pred, average="macro", zero_division=0),
                         "recall_low": recall_score(g["low"], pred, pos_label=1, zero_division=0),
                         "recall_not_low": recall_score(g["low"], pred, pos_label=0, zero_division=0)})
    out = pd.DataFrame(rows).mean().add_prefix("subj_").to_dict() if rows else {}
    out["subj_n_participants"] = len(rows)
    if len(np.unique(low)) == 2:
        out["pooled_auroc"] = roc_auc_score(low, score)
        out["pooled_auprc"] = average_precision_score(low, score)
    return out


def boot_ci(pid, fn, B, seed):
    pid = np.asarray(pid)
    groups = [np.flatnonzero(pid == u) for u in np.unique(pid)]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(B):
        ix = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        v = fn(ix)
        if np.isfinite(v):
            vals.append(v)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if len(vals) > 50 else (np.nan, np.nan)


# ---------------------------------------------------------------- fitting
def _split_indices(d, split, seed):
    if split == "SW":
        pids = d["pid"].unique()
        perm = {p: i for i, p in enumerate(np.random.default_rng(seed).permutation(pids))}
        g = d["pid"].map(perm).to_numpy()
        return list(GroupKFold(n_splits=min(5, len(pids))).split(d, groups=g))
    # TP: last 30% of each participant's eligible days are test
    rank = d.groupby("pid").cumcount()
    size = d.groupby("pid")["pid"].transform("size")
    test = (rank >= np.floor(0.7 * size)).to_numpy()
    return [(np.flatnonzero(~test), np.flatnonzero(test))]


def _fit_predict(est, grid, Xtr, ytr, gtr, Xte, seed):
    m = fit_tuned(est, grid, Xtr, ytr, gtr, scoring="neg_mean_absolute_error", seed=seed)
    # Cap predictions to the training-label range.
    return np.clip(m.predict(Xte), np.nanmin(ytr), np.nanmax(ytr))


def run_profile(df, split, learner, seed=0, low_rule=None):
    """Return a prediction table for one split and learner: L0, L1, L2, L3, C."""
    d = add_history(df)
    d = d[d["n_prior"] >= MIN_HISTORY].reset_index(drop=True)
    fcols = feature_columns(df)
    shuf = add_history(shuffle_days_within_person(df, seed=seed + 1))
    shuf = shuf.set_index(["pid", "date"]).loc[pd.MultiIndex.from_frame(d[["pid", "date"]]), fcols].reset_index(drop=True)
    est, grid = learners()[learner]
    out = {k: np.full(len(d), np.nan) for k in ["L0", "L2", "L3", "C"]}
    for tr, te in _split_indices(d, split, seed):
        a, b = d.iloc[tr], d.iloc[te]
        g = a["pid"].to_numpy()
        out["L0"][te] = a["y"].mean()
        out["L2"][te] = _fit_predict(est, grid, a[fcols], a["y"].to_numpy(), g, b[fcols], seed)
        out["L3"][te] = _fit_predict(est, grid, a[fcols + HIST_COLS], a["y"].to_numpy(), g, b[fcols + HIST_COLS], seed)
        out["C"][te] = _fit_predict(est, grid, shuf.iloc[tr], a["y"].to_numpy(), g, shuf.iloc[te], seed)
    t = d[["pid", "date", "y"]].copy()
    t["L1"] = d["pm_hist"].to_numpy()
    for k, v in out.items():
        t[k] = v
    t["miss"] = d[fcols].isna().mean(axis=1).to_numpy()
    t = t.dropna(subset=["L0", "L1", "L2", "L3", "C"]).reset_index(drop=True)
    return t


def evaluate_profile(t, low_rule, B=1000, seed=0, train_low_rate=None):
    pid, y = t["pid"].to_numpy(), t["y"].to_numpy(float)
    res = {"n_rows": len(t), "n_participants": int(t["pid"].nunique())}
    low = low_rule(y).astype(int)
    rate = train_low_rate if train_low_rate is not None else low.mean()
    for k in ["L0", "L1", "L2", "L3", "C"]:
        p = t[k].to_numpy(float)
        res[f"{k}_MAE"] = float(np.abs(p - y).mean())
        res[f"{k}_RMSE"] = float(np.sqrt(((p - y) ** 2).mean()))
        res[f"{k}_CCC"] = ccc(y, p)
        res[f"{k}_between_CCC"] = between_ccc(pid, y, p)
        res[f"{k}_within_CCC"] = within_ccc(pid, y, p)
        # orient so a higher score means more likely an event (bug fix: events may be high or low labels)
        orient = 1.0 if low.any() and (~low.astype(bool)).any() and y[low == 1].mean() > y[low == 0].mean() else -1.0
        score = orient * p
        cut = np.quantile(score, 1 - rate) if 0 < rate < 1 else np.inf
        for m, v in subject_level(pid, low, score, cut).items():
            res[f"{k}_{m}"] = v
    res["low_day_rate"] = float(low.mean())
    P = {k: t[k].to_numpy(float) for k in ["L1", "L2", "L3", "C"]}
    res["L2_within_CCC_ci"] = boot_ci(pid, lambda ix: within_ccc(pid[ix], y[ix], P["L2"][ix]), B, seed)
    res["L2_minus_C_within_ci"] = boot_ci(pid, lambda ix: within_ccc(pid[ix], y[ix], P["L2"][ix])
                                          - within_ccc(pid[ix], y[ix], P["C"][ix]), B, seed)
    res["L2_between_CCC_ci"] = boot_ci(pid, lambda ix: between_ccc(pid[ix], y[ix], P["L2"][ix]), B, seed)
    res["L3_minus_L1_within_ci"] = boot_ci(pid, lambda ix: within_ccc(pid[ix], y[ix], P["L3"][ix])
                                           - within_ccc(pid[ix], y[ix], P["L1"][ix]), B, seed)
    res["L1_minus_L3_MAE_ci"] = boot_ci(pid, lambda ix: np.abs(P["L1"][ix] - y[ix]).mean()
                                        - np.abs(P["L3"][ix] - y[ix]).mean(), B, seed)
    # robustness under missingness (L2, within-person absolute error by tertile)
    yc = y - t.groupby("pid")["y"].transform("mean").to_numpy()
    pc = P["L2"] - t.assign(p=P["L2"]).groupby("pid")["p"].transform("mean").to_numpy()
    err = np.abs(pc - yc)
    tert = pd.qcut(t["miss"].rank(method="first"), 3, labels=[0, 1, 2]).astype(int).to_numpy()
    by = [float(err[tert == k].mean()) for k in range(3)]
    res["L2_within_MAE_by_missing_tertile"] = by
    res["missing_tertile_means"] = [float(t["miss"].to_numpy()[tert == k].mean()) for k in range(3)]
    res["L2_missing_slope"] = float(np.polyfit([0, 1, 2], by, 1)[0])
    # readings
    lo = lambda ci: ci[0] if ci and np.isfinite(ci[0]) else np.nan  # noqa: E731
    res["R1_within_detected"] = bool(lo(res["L2_within_CCC_ci"]) > 0 and lo(res["L2_minus_C_within_ci"]) > 0)
    res["R2_between_detected"] = bool(lo(res["L2_between_CCC_ci"]) > 0)
    res["R3_incremental_detected"] = bool(lo(res["L3_minus_L1_within_ci"]) > 0 or lo(res["L1_minus_L3_MAE_ci"]) > 0)
    res["R4_order_MAE"] = " < ".join(sorted(["L0", "L1", "L2", "L3"], key=lambda k: res[f"{k}_MAE"]))
    res["R4_order_within_CCC"] = " > ".join(sorted(["L0", "L1", "L2", "L3"],
                                                   key=lambda k: -np.nan_to_num(res[f"{k}_within_CCC"], nan=-9)))
    return res
