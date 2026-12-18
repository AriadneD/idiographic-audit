#!/usr/bin/env python3
"""Idiographic reading (R1) for personalized models, one dataset-outcome per call.

Addresses the objection that population models cannot show idiographic signal but personalized or
sequence-aware models could. Split: temporal (each person's first 70% of labeled days train, last
30% test), the only split where a personalized model can be evaluated.
Models (fitted separately for each person on that person's training days only):
  personal      ridge regression (alpha by leave-one-out within the person) on same-day features
  personal_ctx  the same, plus 7-day trailing means of every feature (recent context, a simple
                sequence model)
Each model is also fitted on the person's features shuffled across their own days (time-shuffled
control, 3 shuffle seeds). Predictions are capped to the person's training label range (as in D1).
R1 rule (as in the profile): within-person CCC lower 95% bound > 0 and (model minus
shuffled) within-person CCC lower bound > 0, at 2 or more of 3 seeds. Participant bootstrap.
Summary statistics only.
"""
import argparse, json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


def add_context(df, fcols):
    df = df.sort_values(["pid", "date"]).copy()
    ctx = df.groupby("pid")[fcols].transform(lambda s: s.rolling(7, min_periods=1).mean())
    ctx.columns = [c + "_ctx7" for c in fcols]
    return pd.concat([df, ctx], axis=1), fcols + list(ctx.columns)


def fit_person(Xtr, ytr, Xte):
    keep = [c for c in Xtr.columns if Xtr[c].notna().any()]
    if len(keep) == 0 or len(np.unique(ytr)) < 2:
        return np.full(len(Xte), float(np.mean(ytr)))
    m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13)))
    m.fit(Xtr[keep], ytr)
    return np.clip(m.predict(Xte[keep]), ytr.min(), ytr.max())


def predict_all(d, cols, shuffle_seed=None):
    out = np.full(len(d), np.nan)
    rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
    for _, g in d.groupby("pid"):
        ix = g.index.to_numpy(); n = len(ix); ntr = int(np.floor(0.7 * n))
        if ntr < 15 or n - ntr < 3:
            continue
        X = g[cols].reset_index(drop=True)
        if rng is not None:
            X = X.iloc[rng.permutation(n)].reset_index(drop=True)
        y = g["y"].to_numpy(float)
        out[ix[ntr:]] = fit_person(X.iloc[:ntr], y[:ntr], X.iloc[ntr:])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True); ap.add_argument("--outcome", required=True)
    ap.add_argument("--root", required=True); ap.add_argument("--code", default=".")
    ap.add_argument("--B", type=int, default=1000); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.code).resolve()))
    import extra_metrics as em
    from dpaudit.profile import within_ccc, boot_ci
    df, _ = em.load(a.source, a.outcome, a.root, a.code)
    df = df.dropna(subset=["y"]); df["date"] = pd.to_datetime(df["date"])
    fcols = [c for c in df.columns if c.startswith("f_")]
    d, ctx_cols = add_context(df, fcols)
    d = d.reset_index(drop=True)
    res = {"source": a.source, "outcome": a.outcome}
    for name, cols in [("personal", fcols), ("personal_ctx", ctx_cols)]:
        p = predict_all(d, cols)
        ok = np.isfinite(p)
        pid, y = d["pid"].to_numpy()[ok], d["y"].to_numpy(float)[ok]
        w = within_ccc(pid, y, p[ok])
        w_ci = boot_ci(pid, lambda ix: within_ccc(pid[ix], y[ix], p[ok][ix]), a.B, 0)
        seeds = []
        for s in range(3):
            c = predict_all(d, cols, shuffle_seed=s)[ok]
            diff = lambda ix: within_ccc(pid[ix], y[ix], p[ok][ix]) - within_ccc(pid[ix], y[ix], c[ix])  # noqa: E731
            d_ci = boot_ci(pid, diff, a.B, s)
            seeds.append({"shuffled_within_ccc": within_ccc(pid, y, c), "diff_ci95": list(d_ci),
                          "R1": bool(w_ci[0] > 0 and d_ci[0] > 0)})
        res[name] = {"n_people": int(len(np.unique(pid))), "n_test_rows": int(ok.sum()),
                     "within_ccc": w, "within_ccc_ci95": list(w_ci), "seeds": seeds,
                     "R1_detected": sum(x["R1"] for x in seeds) >= 2}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"personal_{a.source}_{a.outcome}.json").write_text(json.dumps(res, indent=1, default=float))
    for name in ["personal", "personal_ctx"]:
        r = res[name]
        print(a.source, a.outcome, name, "within CCC %.3f [%.3f, %.3f]" % (r["within_ccc"], *r["within_ccc_ci95"]),
              "shuffled %.3f" % np.mean([s["shuffled_within_ccc"] for s in r["seeds"]]),
              "R1", r["R1_detected"], "people", r["n_people"])


if __name__ == "__main__":
    main()
