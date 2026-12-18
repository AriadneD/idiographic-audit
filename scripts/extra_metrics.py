#!/usr/bin/env python3
"""Remaining validity-audit metrics for PMData and LifeSnaps (one dataset-outcome per call).

Mirrors the GLOBEM audit table so the three benchmarks can be compared row by row.

Classification (event = the outcome's event rule, as in the profile):
    history   score = the person's past event rate (expanding mean of earlier events), no sensing
    sensing   tuned logistic regression on passive features only
    shuffled  the same model on features permuted across each person's own days (control)
  Splits: SW (5-fold, people held out) and TP (each person's last 30% of days, same people).
  Threshold for each predictor is chosen on training rows to maximize balanced accuracy.
  Metrics: balanced accuracy, macro F1, recall (sensitivity), specificity, ROC AUC, PR AUC,
  Brier score, calibration slope, mean within-person ROC AUC, prevalence.
  Participant bootstrap 95% intervals for balanced accuracy (history, sensing, difference).
Robustness: TP balanced accuracy by tertile of each person's missing-feature share.
Data quality: label compliance, retention, per-feature coverage on labeled days.
Writes one JSON per call. Summary statistics only.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                             f1_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
MIN_HISTORY = 3


def split_indices(d, split, seed):
    if split == "SW":
        pids = d["pid"].unique()
        perm = {p: i for i, p in enumerate(np.random.default_rng(seed).permutation(pids))}
        g = d["pid"].map(perm).to_numpy()
        return list(GroupKFold(n_splits=min(5, len(pids))).split(d, groups=g))
    rank = d.groupby("pid").cumcount()
    size = d.groupby("pid")["pid"].transform("size")
    test = (rank >= np.floor(0.7 * size)).to_numpy()
    return [(np.flatnonzero(~test), np.flatnonzero(test))]


def shuffle_within(d, fcols, seed):
    rng = np.random.default_rng(seed)
    out = d.copy()
    for _, ix in d.groupby("pid").indices.items():
        out.iloc[ix, [out.columns.get_loc(c) for c in fcols]] = d.iloc[rng.permutation(ix)][fcols].to_numpy()
    return out


def fit_logit(X, y, g, seed):
    if len(np.unique(y)) < 2:
        return None
    est = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                        LogisticRegression(class_weight="balanced", max_iter=2000))
    k = min(3, len(np.unique(g)))
    gs = GridSearchCV(est, {"logisticregression__C": np.logspace(-3, 2, 6)}, scoring="roc_auc",
                      cv=GroupKFold(n_splits=k), n_jobs=1)
    gs.fit(X, y, groups=g)
    return gs.best_estimator_


def best_cut(y, s):
    qs = np.unique(np.quantile(s, np.linspace(0.02, 0.98, 49)))
    if len(qs) == 0 or len(np.unique(y)) < 2:
        return 0.5
    return float(max(qs, key=lambda c: balanced_accuracy_score(y, (s >= c).astype(int))))


def cal_slope(y, p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    if len(np.unique(y)) < 2:
        return np.nan
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(np.log(p / (1 - p)).reshape(-1, 1), y)
    return float(lr.coef_[0, 0])


def within_auroc(pid, y, s):
    vals = []
    for u in np.unique(pid):
        m = pid == u
        if y[m].sum() >= 2 and (1 - y[m]).sum() >= 2:
            vals.append(roc_auc_score(y[m], s[m]))
    return (float(np.mean(vals)) if vals else np.nan), len(vals)


def metrics(pid, y, s, pred, prob):
    two = len(np.unique(y)) == 2
    w, nw = within_auroc(pid, y, s)
    return {"bal_acc": balanced_accuracy_score(y, pred) if two else np.nan,
            "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
            "recall": recall_score(y, pred, pos_label=1, zero_division=0),
            "specificity": recall_score(y, pred, pos_label=0, zero_division=0),
            "auroc": roc_auc_score(y, s) if two else np.nan,
            "auprc": average_precision_score(y, s) if two else np.nan,
            "brier": brier_score_loss(y, prob) if prob is not None else np.nan,
            "cal_slope": cal_slope(y, prob) if prob is not None else np.nan,
            "within_auroc": w, "within_auroc_n": nw}


def boot(pid, fn, B, seed):
    groups = [np.flatnonzero(pid == u) for u in np.unique(pid)]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(B):
        ix = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        try:
            v = fn(ix)
        except ValueError:
            continue
        if np.isfinite(v):
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if len(vals) > 50 else [np.nan, np.nan]


def prepare(df, low):
    d = df.sort_values(["pid", "date"]).reset_index(drop=True).copy()
    d["e"] = low(d["y"].to_numpy(float)).astype(int)
    g = d.groupby("pid")
    d["n_prior"] = g.cumcount()
    d["hist"] = g["e"].transform(lambda s: s.shift(1).expanding().mean())
    return d[d["n_prior"] >= MIN_HISTORY].reset_index(drop=True)


def run_split(d, fcols, split, seed, B):
    sh = shuffle_within(d, fcols, seed + 1)
    S = {k: np.full(len(d), np.nan) for k in ["history", "sensing", "shuffled"]}
    P = {k: np.full(len(d), np.nan) for k in ["history", "sensing", "shuffled"]}
    C = {k: np.full(len(d), np.nan) for k in S}
    for tr, te in split_indices(d, split, seed):
        a, b = d.iloc[tr], d.iloc[te]
        ya, g = a["e"].to_numpy(), a["pid"].to_numpy()
        S["history"][te] = P["history"][te] = b["hist"].to_numpy()
        C["history"][te] = best_cut(ya, a["hist"].to_numpy())
        for k, src in [("sensing", d), ("shuffled", sh)]:
            m = fit_logit(src.iloc[tr][fcols], ya, g, seed)
            if m is None:
                continue
            ptr, pte = m.predict_proba(src.iloc[tr][fcols])[:, 1], m.predict_proba(src.iloc[te][fcols])[:, 1]
            S[k][te] = P[k][te] = pte
            C[k][te] = best_cut(ya, ptr)
    ok = np.isfinite(S["sensing"]) & np.isfinite(S["history"])
    pid, y = d["pid"].to_numpy()[ok], d["e"].to_numpy()[ok]
    res = {"n_rows": int(ok.sum()), "n_participants": int(len(np.unique(pid))), "prevalence": float(y.mean())}
    pred = {}
    for k in S:
        s, c, p = S[k][ok], C[k][ok], P[k][ok]
        if not np.isfinite(s).all():
            continue
        pred[k] = (s >= c).astype(int)
        res[k] = metrics(pid, y, s, pred[k], p)  # each row thresholded with its own fold's cut
    if len(np.unique(y)) == 2 and "sensing" in pred:
        ba = lambda k, ix: balanced_accuracy_score(y[ix], pred[k][ix])  # noqa: E731
        res["ci_bal_acc_history"] = boot(pid, lambda ix: ba("history", ix), B, seed)
        res["ci_bal_acc_sensing"] = boot(pid, lambda ix: ba("sensing", ix), B, seed)
        res["ci_bal_acc_history_minus_sensing"] = boot(pid, lambda ix: ba("history", ix) - ba("sensing", ix), B, seed)
    # robustness by missing-data tertile (person-level missing share in the evaluated rows)
    miss = d[fcols].isna().mean(axis=1).to_numpy()[ok]
    pm = pd.Series(miss).groupby(pid).transform("mean").to_numpy()
    if len(np.unique(pm)) >= 3 and "sensing" in pred:
        tert = pd.qcut(pd.Series(pm).rank(method="first"), 3, labels=["low", "mid", "high"]).to_numpy()
        rob = {}
        for t in ["low", "mid", "high"]:
            m = tert == t
            if len(np.unique(y[m])) == 2:
                rob[t] = {"missing_share": float(miss[m].mean()),
                          "history": balanced_accuracy_score(y[m], pred["history"][m]),
                          "sensing": balanced_accuracy_score(y[m], pred["sensing"][m])}
        res["robustness_by_missing_tertile"] = rob
    return res


def quality(df, fcols):
    d = df.sort_values(["pid", "date"])
    comp, ret8, retmid, cov = [], [], [], {}
    study_start, study_end = d["date"].min(), d["date"].max()
    mid = study_start + (study_end - study_start) / 2
    for _, g in d.groupby("pid"):
        span = (g["date"].max() - g["date"].min()).days + 1
        comp.append(g["date"].nunique() / span)
        ret8.append(float((g["date"] >= g["date"].min() + pd.Timedelta(days=49)).any()))
        retmid.append(float((g["date"] >= mid).any()))
    for c in fcols:
        cov[c] = float(d.groupby("pid")[c].apply(lambda s: s.notna().mean()).median())
    cv = pd.Series(cov).sort_values()
    return {"label_compliance_median": float(np.median(comp)),
            "label_compliance_iqr": [float(np.percentile(comp, 25)), float(np.percentile(comp, 75))],
            "retention_week8": float(np.mean(ret8)), "retention_study_midpoint": float(np.mean(retmid)),
            "feature_coverage_median_across_features": float(cv.median()),
            "feature_coverage_lowest": {k: round(v, 3) for k, v in cv.head(5).items()},
            "feature_coverage_highest": {k: round(v, 3) for k, v in cv.tail(5).items()},
            "n_features": len(fcols), "n_participants": int(d["pid"].nunique()), "n_label_days": len(d)}


def load(source, outcome, root, code_dir):
    sys.path.insert(0, str(code_dir))
    if source == "pmdata":
        from dpaudit.pmdata import load_pmdata
        LOW = {"stress": lambda y: y <= 2, "mood": lambda y: y <= 2, "fatigue": lambda y: y <= 2,
               "sleep_quality": lambda y: y <= 2, "soreness": lambda y: y <= 2, "readiness": lambda y: y <= 4}
        return load_pmdata(root, outcome), LOW[outcome]
    if source == "crosscheck":
        # event = bad state: rating 2 or 3 on negative items, 0 or 1 on positive items (items scored 0 to 3)
        from dpaudit.crosscheck import load_crosscheck
        neg = {"DEPRESSED", "STRESSED", "VOICES", "SEEING_THINGS", "HARM"}
        low = (lambda y: y >= 2) if outcome in neg else (lambda y: y <= 1)
        return load_crosscheck(root, outcome), low
    # lifesnaps_profile.py runs its own command-line job at import; execute only its definitions
    src = (Path(code_dir) / "lifesnaps_profile.py").read_text().split("\nap = argparse.ArgumentParser()")[0]
    ns = {"__name__": "lifesnaps_defs"}
    exec(compile(src, "lifesnaps_profile.py", "exec"), ns)
    df, low, _ = ns["build"](root, outcome)
    return df, low


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--outcome", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--code", default=".")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--B", type=int, default=500)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    df, low = load(a.source, a.outcome, a.root, a.code)
    df = df.dropna(subset=["y"])
    df["date"] = pd.to_datetime(df["date"])
    fcols = [c for c in df.columns if c.startswith("f_")]
    d = prepare(df, low)
    res = {"source": a.source, "outcome": a.outcome, "quality": quality(df, fcols)}
    for split in ["SW", "TP"]:
        seeds = [int(s) for s in a.seeds.split(",")] if split == "SW" else [0]
        res[split] = {f"s{s}": run_split(d, fcols, split, s, a.B) for s in seeds}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.source}_{a.outcome}.json").write_text(json.dumps(res, indent=1, default=float))
    tp = res["TP"]["s0"]
    print(a.source, a.outcome, "TP bal_acc hist/sens/shuf",
          *(round(tp.get(k, {}).get("bal_acc", np.nan), 3) for k in ["history", "sensing", "shuffled"]))


if __name__ == "__main__":
    main()
