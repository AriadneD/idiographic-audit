"""P2: replication of GLOBEM's single-dataset protocol, with history-only references and controls.

Protocol (Xu et al., 2022, Sec. 5.3): for each person, the first 80% of label-weeks train and the
last 20% test; one model is trained on all people's training rows. Outcome: binary `dep`.
Metrics: balanced accuracy and ROC AUC.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from .learners import classifiers, fit_tuned, published, score_of

SEGMENTS = ("14dhist", "morning", "afternoon", "evening", "night")


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_p2(root, institution, min_weeks=5, epoch_window=14) -> pd.DataFrame:
    base = Path(root) / institution
    lab = pd.read_csv(base / "SurveyData" / "dep_weekly.csv")
    lab = pd.DataFrame({"pid": lab["pid"].astype(str), "date": pd.to_datetime(lab["date"]),
                        "y": pd.to_numeric(lab["dep"].astype(float), errors="coerce")}).dropna()
    lab["y"] = lab["y"].astype(int)
    lab = lab.groupby(["pid", "date"], as_index=False)["y"].max()
    n = lab.groupby("pid")["date"].transform("size")
    lab = lab[n >= min_weeks]

    path = base / "FeatureData" / "rapids.csv"
    header = pd.read_csv(path, nrows=0).columns
    keep = [c for c in header if c not in ("pid", "date") and "_norm" not in c and "_dis" not in c
            and c.split(":")[-1] in SEGMENTS]
    parts = []
    for ch in pd.read_csv(path, usecols=["pid", "date"] + keep, chunksize=10000, low_memory=False):
        ch["pid"] = ch["pid"].astype(str); ch["date"] = pd.to_datetime(ch["date"])
        ch[keep] = ch[keep].apply(pd.to_numeric, errors="coerce").astype("float32")
        parts.append(ch[ch["pid"].isin(lab["pid"].unique())])
    feats = pd.concat(parts, ignore_index=True); del parts
    hist = [c for c in keep if c.endswith(":14dhist")]
    epoch = [c for c in keep if not c.endswith(":14dhist")]

    rows = []
    for pid, l in lab.groupby("pid"):
        f = feats.loc[feats["pid"] == pid].drop(columns="pid").groupby("date").mean().sort_index()
        if f.empty:
            continue
        f = f.asfreq("D")
        # 14-day history features are taken on the label date; daily epoch features are
        # averaged over the 14 days ending on the label date.
        a = f[hist].reindex(l["date"].values)
        b = f[epoch].rolling(epoch_window, min_periods=1).mean().reindex(l["date"].values)
        out = pd.concat([a, b], axis=1)
        out.insert(0, "y", l["y"].values); out.insert(0, "pid", pid)
        rows.append(out.reset_index(names="date"))
    df = pd.concat(rows, ignore_index=True)
    cols = [c for c in keep if df[c].notna().mean() > 0.2]
    df = df[["pid", "date", "y"] + cols].rename(columns={c: c.replace(":", "__") for c in cols})

    plat = base / "ParticipantsInfoData" / "platform.csv"
    if plat.exists():
        p = pd.read_csv(plat).iloc[:, :2]; p.columns = ["pid", "platform"]
        p["pid"] = p["pid"].astype(str); p["platform"] = p["platform"].astype(str).str.lower()
        df = df.merge(p.drop_duplicates("pid"), on="pid", how="left")
    else:
        df["platform"] = "unknown"
    return df.sort_values(["pid", "date"]).reset_index(drop=True)


def split_past_future(df, frac=0.8):
    rank = df.groupby("pid").cumcount()
    n = df.groupby("pid")["pid"].transform("size")
    is_train = rank < np.floor(frac * n)
    return df[is_train].copy(), df[~is_train].copy()


def split_people_out(train, test, frac=0.2, seed=0):
    """P2-LUO: hold out ~20% of people entirely, stratified by training-period depression rate."""
    rng = np.random.default_rng(seed)
    rate = train.groupby("pid")["y"].mean()
    bins = pd.qcut(rate.rank(method="first"), 4, labels=False)
    held = []
    for b in range(4):
        ids = rate.index[bins == b].to_numpy()
        held += list(rng.choice(ids, max(1, int(round(frac * len(ids)))), replace=False))
    held = set(held)
    return train[~train["pid"].isin(held)].copy(), test[test["pid"].isin(held)].copy()


def shuffle_weeks(df, cols, seed=0):
    rng = np.random.default_rng(seed)
    out = df.copy()
    for _, idx in out.groupby("pid").groups.items():
        idx = np.asarray(idx)
        out.loc[idx, cols] = out.loc[rng.permutation(idx), cols].to_numpy()
    return out


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
def history_scores(train, test):
    rate = train.groupby("pid")["y"].mean()
    last = train.groupby("pid")["y"].last()
    out = pd.DataFrame(index=test.index)
    out["person_rate"] = test["pid"].map(rate).to_numpy()
    out["last_label"] = test["pid"].map(last).to_numpy()
    out["majority"] = float(train["y"].mean() >= 0.5)
    return out


def sensing_scores(train, test, seed=0, include_published=True):
    feats = [c for c in train.columns if c.startswith("f_")]
    gen = [c for c in feats if c.endswith("__14dhist")]
    y, g = train["y"].to_numpy(), train["pid"].to_numpy()
    out, preds = {}, {}
    specs = {k: (e, gr, gen) for k, (e, gr) in classifiers(len(gen)).items()}
    if include_published:
        specs.update(published(feats + ["platform"]))
    for name, (est, grid, cols) in specs.items():
        try:
            m = fit_tuned(est, grid, train[cols], y, g, scoring="roc_auc", seed=seed)
            out[name] = score_of(m, test[cols])
            preds[name] = np.asarray(m.predict(test[cols])).astype(int)
        except Exception as e:  # noqa: BLE001
            print(f"  [warn] {name} failed: {type(e).__name__}: {e}")
    return pd.DataFrame(out, index=test.index), pd.DataFrame(preds, index=test.index)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def _ba(y, p):
    return balanced_accuracy_score(y, p) if len(np.unique(y)) == 2 else np.nan


def _auc(y, s):
    return roc_auc_score(y, s) if len(np.unique(y)) == 2 and np.std(s) > 0 else np.nan


def boot_people(test, fn, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    groups = [np.asarray(ix) for ix in test.groupby("pid").indices.values()]
    vals = []
    for _ in range(B):
        pick = rng.integers(0, len(groups), len(groups))
        v = fn(np.concatenate([groups[i] for i in pick]))
        if np.isfinite(v):
            vals.append(v)
    return np.asarray(vals)


def score_table(test, scores, preds, B=2000, seed=0):
    t = test.reset_index(drop=True)
    y = t["y"].to_numpy()
    rows = []
    for name in scores.columns:
        s = scores[name].to_numpy()
        p = preds[name].to_numpy() if name in preds.columns else (s >= 0.5).astype(int)
        ba = boot_people(t, lambda ix: _ba(y[ix], p[ix]), B, seed)
        rows.append({"model": name, "balanced_accuracy": _ba(y, p), "BA_lo": np.percentile(ba, 2.5),
                     "BA_hi": np.percentile(ba, 97.5), "roc_auc": _auc(y, s)})
    return pd.DataFrame(rows)


def compare_to_reference(test, preds_a, preds_ref, B=2000, seed=0):
    """Bootstrap the BA difference (a - ref) over test people; one-sided p for a > ref."""
    t = test.reset_index(drop=True); y = t["y"].to_numpy()
    a, r = np.asarray(preds_a), np.asarray(preds_ref)
    d = boot_people(t, lambda ix: _ba(y[ix], a[ix]) - _ba(y[ix], r[ix]), B, seed)
    point = _ba(y, a) - _ba(y, r)
    p = ((d <= 0).sum() + 1) / (len(d) + 1)
    return point, float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float(p)


# --------------------------------------------------------------------------
# Full P2 run for one dataset
# --------------------------------------------------------------------------
def run_p2(df, seed=0, B=2000, include_published=True, do_luo=True, log=print):
    res = {}
    train, test = split_past_future(df)
    test_r = test.reset_index(drop=True)
    feats = [c for c in df.columns if c.startswith("f_")]

    # persistence and prevalence
    maj = train.groupby("pid")["y"].mean().ge(0.5).astype(int)
    res["persistence"] = float((test["pid"].map(maj) == test["y"]).mean())
    res["prevalence_train"], res["prevalence_test"] = float(train["y"].mean()), float(test["y"].mean())
    res["n_people"], res["n_train"], res["n_test"] = int(df["pid"].nunique()), len(train), len(test)

    log("  P2 history references")
    hs = history_scores(train, test).reset_index(drop=True)
    hp = pd.DataFrame({"person_rate": (hs["person_rate"] >= 0.5).astype(int),
                       "last_label": hs["last_label"].astype(int), "majority": hs["majority"].astype(int)})
    log("  P2 sensing models (real weeks)")
    ss, sp = sensing_scores(train, test, seed, include_published)
    ss, sp = ss.reset_index(drop=True), sp.reset_index(drop=True)
    log("  P2 sensing models (shuffled weeks)")
    tr_s = shuffle_weeks(train, feats, seed + 1); te_s = shuffle_weeks(test, feats, seed + 2)
    ss2, sp2 = sensing_scores(tr_s, te_s, seed, include_published)
    ss2 = ss2.reset_index(drop=True).add_suffix(" [shuffled weeks]")
    sp2 = sp2.reset_index(drop=True).add_suffix(" [shuffled weeks]")

    table = score_table(test_r, pd.concat([hs, ss, ss2], axis=1), pd.concat([hp, sp, sp2], axis=1), B, seed)
    res["table"] = table

    sensing = [c for c in sp.columns]
    real = table[table["model"].isin(sensing)].sort_values("balanced_accuracy", ascending=False)
    best = real.iloc[0]["model"]
    res["best_sensing"] = best
    res["H5"] = dict(zip(["dBA", "lo", "hi", "p"],
                         compare_to_reference(test_r, sp[best], hp["person_rate"], B, seed)))
    # shuffled-week drop per sensing model (exploratory)
    drops = []
    for m in sensing:
        if f"{m} [shuffled weeks]" in sp2.columns:
            pt, lo, hi, p = compare_to_reference(test_r, sp[m], sp2[f"{m} [shuffled weeks]"], B, seed)
            drops.append({"model": m, "BA_real_minus_shuffled": pt, "lo": lo, "hi": hi, "p": p})
    res["shuffle_drop"] = pd.DataFrame(drops)

    # platform subgroups
    sub = []
    for plat, ix in test_r.groupby(test_r.get("platform", pd.Series("unknown", index=test_r.index))).groups.items():
        ix = np.asarray(ix)
        sub.append({"platform": plat, "n": len(ix),
                    "BA_person_rate": _ba(test_r["y"].to_numpy()[ix], hp["person_rate"].to_numpy()[ix]),
                    "BA_best_sensing": _ba(test_r["y"].to_numpy()[ix], sp[best].to_numpy()[ix])})
    res["platform"] = pd.DataFrame(sub)

    if do_luo:
        log("  P2-LUO (people held out)")
        tr_l, te_l = split_people_out(train, test, seed=seed)
        te_lr = te_l.reset_index(drop=True)
        ss3, sp3 = sensing_scores(tr_l, te_l, seed, include_published)
        maj_all = float(tr_l["y"].mean() >= 0.5)
        h3 = pd.DataFrame({"majority": np.full(len(te_l), maj_all)})
        res["luo_table"] = score_table(te_lr, pd.concat([h3, ss3.reset_index(drop=True)], axis=1),
                                       pd.concat([h3.astype(int), sp3.reset_index(drop=True)], axis=1), B, seed)
    return res
