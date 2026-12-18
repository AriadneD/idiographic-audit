#!/usr/bin/env python3
"""Within-person reliability of outcome labels, and the ceiling it places on idiographic agreement.

Model (Heise, 1969; the AR(1)-plus-measurement-error model used for experience-sampling data,
Schuurman and Hamaker, 2019): within each person, observed y_t = true state x_t + error e_t,
x_t follows a first-order autoregression with coefficient phi, e_t is independent noise.
With within-person-centered labels and pooled autocovariances g0, g1, g2 at lags 0, 1, 2 (pairs of
reports exactly 1 and 2 time units apart):
    phi = g2 / g1,  true-state variance = g1^2 / g2,  reliability = g1^2 / (g2 * g0).
Reliability is the share of within-person label variance that is stable state rather than noise.
No predictor can correlate with the observed within-person label more than sqrt(reliability), so
sqrt(reliability) bounds within-person correlation, and therefore idiographic CCC.
95% intervals: participant bootstrap (B resamples). Estimates outside [0, 1] are reported as found
and flagged, because the model does not fit when g1 or g2 is near zero or negative.
Summary statistics only.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd


def acov(d, unit_days, lag):
    num, n = 0.0, 0
    for _, g in d.groupby("pid"):
        s = g.set_index("t")["yc"]
        j = s.index.intersection(s.index + lag)
        if len(j):
            a, b = s.loc[j - lag].to_numpy(), s.loc[j].to_numpy()
            num += float((a * b).sum()); n += len(j)
    return num / n if n else np.nan, n


def estimate(d):
    g0 = float((d["yc"] ** 2).mean())
    g1, n1 = acov(d, None, 1); g2, n2 = acov(d, None, 2)
    rel = g1 ** 2 / (g2 * g0) if g2 and g2 > 0 and g0 > 0 else np.nan
    return {"g0": g0, "g1": g1, "g2": g2, "phi": g2 / g1 if g1 else np.nan, "reliability": rel, "pairs_lag1": n1, "pairs_lag2": n2}


def prep(df, unit_days):
    d = df.dropna(subset=["y"]).copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d.groupby(["pid", "date"], as_index=False)["y"].mean()
    d["t"] = ((d["date"] - d["date"].min()).dt.days // unit_days).astype(int)
    d = d.groupby(["pid", "t"], as_index=False)["y"].mean()
    d = d[d.groupby("pid")["pid"].transform("size") >= 5]
    d["yc"] = d["y"] - d.groupby("pid")["y"].transform("mean")
    return d


def run(df, unit_days, B=int(__import__("os").environ.get("REL_B", "1000")), seed=0):
    d = prep(df, unit_days)
    est = estimate(d)
    pids = d["pid"].unique(); rng = np.random.default_rng(seed); vals = []
    parts = {p: g for p, g in d.groupby("pid")}
    for _ in range(B):
        pick = rng.choice(pids, len(pids))
        bd = pd.concat([parts[p].assign(pid=f"{p}_{i}") for i, p in enumerate(pick)])
        r = estimate(bd)["reliability"]
        if np.isfinite(r):
            vals.append(r)
    ci = [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if len(vals) > 50 else [np.nan, np.nan]
    rel = est["reliability"]
    est.update({"ci95": ci, "n_people": int(len(pids)), "n_reports": int(len(d)),
                "ceiling_within_r": float(np.sqrt(rel)) if np.isfinite(rel) and 0 <= rel <= 1 else np.nan,
                "flag": "" if np.isfinite(rel) and 0 <= rel <= 1 else "model does not fit (estimate outside 0 to 1 or undefined)"})
    return est


if __name__ == "__main__":
    source, root, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
    res = {}
    only = __import__("os").environ.get("REL_ONLY", "")
    keep = lambda name: not only or name in only.split(",")  # noqa: E731
    if source == "pmdata":
        sys.path.insert(0, "."); from dpaudit.pmdata import load_pmdata
        for o in ["mood", "stress", "fatigue", "sleep_quality", "soreness", "readiness"]:
            res[o] = run(load_pmdata(root, o), 1)
    elif source == "lifesnaps":
        code = Path(sys.argv[4])
        src = (code / "lifesnaps_profile.py").read_text().split("\nap = argparse.ArgumentParser()")[0]
        ns = {"__name__": "defs"}; exec(compile(src, "lifesnaps_profile.py", "exec"), ns)
        for o in [o for o in ["tired", "rested", "tense", "sad", "happy"] if keep(o)]:
            df, _, _ = ns["build"](root, o); res[o] = run(df, 1)
    else:
        for k in [k for k in [1, 2, 3, 4] if keep(str(k))]:
            df = pd.read_pickle(Path(root) / f"INS-W_{k}.pkl")
            for o, c in [("depression", "y_dep"), ("anxiety", "y_anx"), ("phq4", "y_phq4")]:
                if df[c].notna().sum() > 0:
                    res[f"INS-W_{k}_{o}"] = run(df[["pid", "date"]].assign(y=df[c]), 7)
    tag = f"_{only.replace(',', '_')}" if only else ""
    (out / f"reliability_{source}{tag}.json").write_text(json.dumps(res, indent=1, default=float))
    for k, v in res.items():
        print(f"{source} {k}: reliability {v['reliability']:.2f} [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}] phi {v['phi']:.2f} "
              f"ceiling r {v['ceiling_within_r']:.2f} people {v['n_people']} lag1 pairs {v['pairs_lag1']} {v['flag']}")
