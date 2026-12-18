#!/usr/bin/env python3
"""Subgroup (fairness) analysis of benchmark validity, one dataset-outcome-attribute per call.

Question: do the audit's conclusions (history vs sensing, within-person signal) hold equally across
participant groups, or does benchmark performance differ by group?

Predictors and splits are the same as extra_metrics.py (history = past event rate; sensing = tuned
logistic regression on passive features; SW = people held out, 3 seeds pooled; TP = each person's last
30% of days). Each test row is scored once per seed with its own fold's threshold.
Per group: participants, test rows, prevalence, balanced accuracy and AUROC (history, sensing),
mean within-person AUROC (history, sensing), and history-minus-sensing balanced accuracy.
Gaps (group A minus group B) for sensing balanced accuracy, sensing AUROC, sensing within-person AUROC
and the history-minus-sensing advantage, with 95% intervals from a participant bootstrap stratified by
group (B resamples). Groups with fewer than MIN_PEOPLE participants are reported descriptively only.
Writes summary JSON only.
"""
import argparse, json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

warnings.filterwarnings("ignore")
MIN_PEOPLE = 5


def predict(d, fcols, split, seed, em):
    rows = []
    for tr, te in em.split_indices(d, split, seed):
        a, b = d.iloc[tr], d.iloc[te]
        ya, g = a["e"].to_numpy(), a["pid"].to_numpy()
        m = em.fit_logit(a[fcols], ya, g, seed)
        if m is None:
            continue
        ch = em.best_cut(ya, a["hist"].to_numpy())
        cs = em.best_cut(ya, m.predict_proba(a[fcols])[:, 1])
        ps = m.predict_proba(b[fcols])[:, 1]
        rows.append(pd.DataFrame({"pid": b["pid"].to_numpy(), "e": b["e"].to_numpy(), "seed": seed,
                                  "s_hist": b["hist"].to_numpy(), "p_hist": (b["hist"].to_numpy() >= ch).astype(int),
                                  "s_sens": ps, "p_sens": (ps >= cs).astype(int)}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def wauroc(df, s):
    v = [roc_auc_score(g["e"], g[s]) for _, g in df.groupby(["pid", "seed"]) if g["e"].nunique() == 2]
    return float(np.mean(v)) if v else np.nan


def stats(df):
    two = df["e"].nunique() == 2
    ba = lambda p: balanced_accuracy_score(df["e"], df[p]) if two else np.nan  # noqa: E731
    au = lambda s: roc_auc_score(df["e"], df[s]) if two else np.nan  # noqa: E731
    return {"bal_acc_history": ba("p_hist"), "bal_acc_sensing": ba("p_sens"),
            "auroc_history": au("s_hist"), "auroc_sensing": au("s_sens"),
            "within_auroc_history": wauroc(df, "s_hist"), "within_auroc_sensing": wauroc(df, "s_sens"),
            "history_minus_sensing_bal_acc": ba("p_hist") - ba("p_sens")}


def analyse(P, grp, B, seed):
    P = P.assign(group=P["pid"].map(grp)).dropna(subset=["group"])
    out = {"groups": {}}
    for k, g in P.groupby("group"):
        out["groups"][str(k)] = {"n_people": int(g["pid"].nunique()), "n_rows": int(len(g)),
                                 "prevalence": float(g["e"].mean()), **stats(g)}
    labels = sorted(out["groups"])
    if len(labels) != 2 or min(out["groups"][k]["n_people"] for k in labels) < MIN_PEOPLE:
        out["gap_note"] = f"gap not tested (need 2 groups with at least {MIN_PEOPLE} people each)"
        return out
    A, Bg = labels
    keys = ["bal_acc_sensing", "auroc_sensing", "within_auroc_sensing", "history_minus_sensing_bal_acc"]
    point = {k: out["groups"][A][k] - out["groups"][Bg][k] for k in keys}
    idx = {k: {p: np.flatnonzero(P["pid"].to_numpy() == p) for p in P.loc[P.group == k, "pid"].unique()} for k in labels}
    rng = np.random.default_rng(seed); draws = {k: [] for k in keys}
    for _ in range(B):
        parts = {}
        for k in labels:
            ps = list(idx[k]); pick = rng.integers(0, len(ps), len(ps))
            parts[k] = P.iloc[np.concatenate([idx[k][ps[i]] for i in pick])]
        try:
            sa, sb = stats(parts[A]), stats(parts[Bg])
        except ValueError:
            continue
        for k in keys:
            v = sa[k] - sb[k]
            if np.isfinite(v):
                draws[k].append(v)
    out["gap_definition"] = f"{A} minus {Bg}"
    out["gaps"] = {k: {"estimate": float(point[k]),
                       "ci95": [float(np.percentile(draws[k], 2.5)), float(np.percentile(draws[k], 97.5))] if len(draws[k]) > 50 else None}
                   for k in keys}
    return out


def globem_load(cache, outcome):
    df = pd.read_pickle(cache)
    y = {"depression": "y_dep", "anxiety": "y_anx", "phq4": "y_phq4"}[outcome]
    low = (lambda v: v >= 6) if outcome == "phq4" else (lambda v: v >= 0.5)
    keep = ["pid", "date"] + [c for c in df.columns if c.startswith("f_")]
    return df[keep].assign(y=df[y]), low


def groups(source, attr, root, cache):
    if source == "globem":
        inst = Path(cache).stem
        p = pd.read_csv(Path(root) / inst / "ParticipantsInfoData" / "platform.csv")
        p = p[p.platform.isin(["ios", "android"])]
        return dict(zip(p.pid, p.platform))
    if source == "lifesnaps":
        d = pd.read_csv(Path(root) / "csv_rais_anonymized" / "daily_fitbit_sema_df_unprocessed.csv",
                        usecols=["id", "age", "gender", "bmi"], low_memory=False).dropna(subset=[attr]).drop_duplicates("id")
        if attr == "bmi":
            num = pd.to_numeric(d.bmi, errors="coerce")
            lab = np.where(d.bmi.isin([">=25", ">=30"]) | (num >= 25), "bmi_25_plus",
                           np.where(d.bmi.isin(["<19"]) | (num < 25), "bmi_under_25", None))
            return {i: l for i, l in zip(d.id, lab) if l is not None}
        return dict(zip(d.id, d[attr].astype(str)))
    o = pd.read_excel(Path(root) / "participant-overview.xlsx", header=1)
    o["Gender"] = o["Gender"].astype(str).str.strip()
    if attr == "age":
        return {p: ("under_30" if a < 30 else "30_plus") for p, a in zip(o["Participant ID"], o["Age"])}
    return dict(zip(o["Participant ID"], o["Gender"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True); ap.add_argument("--outcome", required=True)
    ap.add_argument("--attr", required=True); ap.add_argument("--root", required=True)
    ap.add_argument("--code", default="."); ap.add_argument("--cache", default="")
    ap.add_argument("--B", type=int, default=500); ap.add_argument("--out", required=True)
    ap.add_argument("--pred_dir", default="", help="cache row-level predictions here (stays on this machine)")
    ap.add_argument("--only", default="", help="compute one piece, e.g. SW:1 or TP:0, cache it and exit")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.code).resolve()))
    import extra_metrics as em
    if a.source == "globem":
        df, low = globem_load(a.cache, a.outcome)
    else:
        df, low = em.load(a.source, a.outcome, a.root, a.code)
    df = df.dropna(subset=["y"]); df["date"] = pd.to_datetime(df["date"])
    fcols = [c for c in df.columns if c.startswith("f_")]
    d = em.prepare(df, low)
    tag = Path(a.cache).stem if a.source == "globem" else a.source
    cache_dir = Path(a.pred_dir) if a.pred_dir else None

    def piece(split, s):
        f = cache_dir / f"{tag}_{a.outcome}_{split}_{s}.pkl" if cache_dir else None
        if f is not None and f.exists():
            return pd.read_pickle(f)
        P = predict(d, fcols, split, s, em)
        if f is not None:
            cache_dir.mkdir(parents=True, exist_ok=True); P.to_pickle(f)
        return P

    if a.only:
        sp, s = a.only.split(":"); piece(sp, int(s)); print("cached", tag, a.outcome, a.only); return
    grp = groups(a.source, a.attr, a.root, a.cache)
    res = {"source": tag, "outcome": a.outcome, "attribute": a.attr,
           "people_with_attribute": int(sum(p in grp for p in d["pid"].unique())), "people_total": int(d["pid"].nunique())}
    for split, seeds in [("SW", [0, 1, 2]), ("TP", [0])]:
        P = pd.concat([piece(split, s) for s in seeds], ignore_index=True)
        res[split] = analyse(P, grp, a.B, 0)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / f"fair_{tag}_{a.outcome}_{a.attr}.json").write_text(json.dumps(res, indent=1, default=float))
    g = res["TP"].get("gaps", {})
    print(tag, a.outcome, a.attr, {k: round(v["estimate"], 3) for k, v in g.items()} or res["TP"].get("gap_note"))


if __name__ == "__main__":
    main()
