"""Meta-evaluation helpers: ranking reliability, calibration and related summaries.

1. Ranking reliability: bootstrap participants, recompute each model's score, and measure how stable
   the model ranking is (rank intervals, probability of being ranked first, Kendall tau to the
   full-sample ranking, share of adjacent model pairs whose difference is distinguishable).
2. Calibration of probability-like predictions on binary outcomes: Brier score, expected calibration
   error (10 equal-width bins), calibration intercept and slope (logistic recalibration).
3. Threshold sensitivity of the profile readings: interval level (90, 95, 99%) and seed rule (1, 2, 3 of 3).
4. Per-participant analysis: distribution of within-participant correlations, leave-one-participant-out
   influence on within-person CCC, and the share of signal from the top 10% of participants.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

from .profile import within_ccc


# ------------------------------------------------------------------ 1. ranking reliability
def _groups(pid):
    pid = np.asarray(pid)
    return [np.flatnonzero(pid == u) for u in np.unique(pid)]


def ranking_reliability(y, pid, preds: dict, score_fn=None, B=1000, seed=0, higher_better=True):
    """preds: name -> prediction array (labels for BA). score_fn(y, p) -> scalar."""
    score_fn = score_fn or (lambda yy, pp: balanced_accuracy_score(yy, pp))
    names = list(preds)
    P = np.vstack([np.asarray(preds[n]) for n in names])
    y = np.asarray(y)
    full = np.array([score_fn(y, P[i]) for i in range(len(names))])
    order = (-full if higher_better else full).argsort()
    full_rank = np.empty(len(names)); full_rank[order] = np.arange(1, len(names) + 1)
    groups = _groups(pid); rng = np.random.default_rng(seed)
    S, R, taus = [], [], []
    for _ in range(B):
        ix = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        s = np.array([score_fn(y[ix], P[i, ix]) for i in range(len(names))])
        o = (-s if higher_better else s).argsort(); r = np.empty(len(names)); r[o] = np.arange(1, len(names) + 1)
        S.append(s); R.append(r); taus.append(kendalltau(full_rank, r)[0])
    S, R = np.array(S), np.array(R)
    rows = []
    for i, n in enumerate(names):
        rows.append({"model": n, "score": float(full[i]), "rank": int(full_rank[i]),
                     "rank_lo": float(np.percentile(R[:, i], 2.5)), "rank_hi": float(np.percentile(R[:, i], 97.5)),
                     "p_rank1": float((R[:, i] == 1).mean())})
    tab = pd.DataFrame(rows).sort_values("rank").reset_index(drop=True)
    # adjacent pairs distinguishable: 95% interval of the score difference excludes 0
    dist = []
    for a, b in zip(order[:-1], order[1:]):
        d = S[:, a] - S[:, b]
        dist.append(bool(np.percentile(d, 2.5) > 0 if higher_better else np.percentile(d, 97.5) < 0))
    summary = {"n_models": len(names), "kendall_tau_median": float(np.median(taus)),
               "kendall_tau_p05": float(np.percentile(taus, 5)),
               "adjacent_pairs_distinguishable": int(sum(dist)), "adjacent_pairs": len(dist),
               "top_model": tab.loc[0, "model"], "top_model_p_rank1": float(tab.loc[0, "p_rank1"])}
    return tab, summary


# ------------------------------------------------------------------ 2. calibration
def calibration(y, p, bins=10):
    y = np.asarray(y, float); p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    brier = float(((p - y) ** 2).mean())
    edges = np.linspace(0, 1, bins + 1); idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    ece = float(sum(abs(p[idx == k].mean() - y[idx == k].mean()) * (idx == k).mean()
                    for k in range(bins) if (idx == k).any()))
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    if len(np.unique(y)) == 2:
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit, y)
        slope, intercept = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    else:
        slope = intercept = np.nan
    curve = [{"bin_mean_pred": float(p[idx == k].mean()), "bin_obs_rate": float(y[idx == k].mean()),
              "n": int((idx == k).sum())} for k in range(bins) if (idx == k).any()]
    return {"brier": brier, "brier_reference_prevalence": float(((y.mean() - y) ** 2).mean()),
            "ece": ece, "cal_slope": slope, "cal_intercept": intercept, "curve": curve}


# ------------------------------------------------------------------ 3. threshold sensitivity
def within_ci_levels(pid, y, p, c, B=1000, seed=0, levels=(90, 95, 99)):
    """Bootstrap within-CCC of p and (p minus control c); return lower bounds at several levels."""
    pid, y, p, c = map(np.asarray, (pid, y, p, c))
    groups = _groups(pid); rng = np.random.default_rng(seed)
    a, d = [], []
    for _ in range(B):
        ix = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        w = within_ccc(pid[ix], y[ix], p[ix]); wc = within_ccc(pid[ix], y[ix], c[ix])
        if np.isfinite(w) and np.isfinite(wc):
            a.append(w); d.append(w - wc)
    out = {}
    for L in levels:
        q = (100 - L) / 2
        out[f"R1_at_{L}"] = bool(np.percentile(a, q) > 0 and np.percentile(d, q) > 0)
    return out


# ------------------------------------------------------------------ 4. per-participant analysis
def per_participant(pid, y, p):
    t = pd.DataFrame({"pid": pid, "y": y, "p": p})
    rows = []
    for u, g in t.groupby("pid"):
        if len(g) >= 4 and g["y"].std() > 0 and g["p"].std() > 0:
            rows.append({"pid": u, "n": len(g), "r": float(np.corrcoef(g["y"], g["p"])[0, 1])})
    r = pd.DataFrame(rows, columns=["pid", "n", "r"])
    full = within_ccc(t["pid"], t["y"], t["p"])
    infl = []
    for u in t["pid"].unique():
        m = t["pid"] != u
        infl.append({"pid": u, "delta": float(within_ccc(t.loc[m, "pid"], t.loc[m, "y"], t.loc[m, "p"]) - full)})
    infl = pd.DataFrame(infl)
    # share of positive within-person signal carried by the top 10% of participants
    if r.empty:
        return {"n_participants": 0, "note": "fewer than 4 test observations per participant",
                "within_ccc_full": float(full), "max_abs_loo_influence": float(infl["delta"].abs().max())}
    pos = r["r"].clip(lower=0) * r["n"]
    top = pos.sort_values(ascending=False)
    k = max(1, int(np.ceil(0.1 * len(top))))
    share = float(top.iloc[:k].sum() / top.sum()) if top.sum() > 0 else np.nan
    return {"n_participants": int(len(r)), "within_r_median": float(r["r"].median()) if len(r) else np.nan,
            "share_positive_r": float((r["r"] > 0).mean()) if len(r) else np.nan,
            "share_r_above_0.3": float((r["r"] > 0.3).mean()) if len(r) else np.nan,
            "top10pct_share_of_positive_signal": share,
            "within_ccc_full": float(full),
            "max_abs_loo_influence": float(infl["delta"].abs().max()),
            "loo_within_ccc_range": [float(full + infl["delta"].min()), float(full + infl["delta"].max())]}
