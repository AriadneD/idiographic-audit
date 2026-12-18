#!/usr/bin/env python3
"""Within-dataset contrast of idiographic signal: bodily minus affective outcomes.

For one dataset, fits the validity-profile ridge model (L2) and the time-shuffled control (C) for every
listed outcome, split and seed (cached as row-level tables), then:
  1. contrast: mean within-person CCC of bodily outcomes minus mean of affective outcomes, with a
     participant bootstrap that resamples the same participants for every outcome and seed, pooled over seeds;
  2. per-outcome R1 p-values: one-sided bootstrap p for within-CCC > 0 and for (L2 - C) > 0, combined as
     the larger of the two (intersection-union test), per seed; used for multiplicity correction.

Usage: contrast.py --dataset pmdata|lifesnaps --root DIR --out DIR [--B 1000]
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dpaudit.profile import run_profile, within_ccc  # noqa: E402

GROUPS = {"pmdata": ({"fatigue", "soreness", "sleep_quality"}, {"mood", "stress"}, ["readiness"]),
          "lifesnaps": ({"tired", "rested"}, {"tense", "sad", "happy"}, []),
          "crosscheck": ({"SLEEPING"}, {"DEPRESSED", "STRESSED", "CALM", "HOPEFUL"}, ["VOICES", "SEEING_THINGS", "HARM", "SOCIAL", "THINK"])}

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True); ap.add_argument("--root", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--B", type=int, default=1000)
ap.add_argument("--seeds", type=int, default=3)
a = ap.parse_args()
bod, aff, extra = GROUPS[a.dataset]
outcomes = sorted(bod) + sorted(aff) + extra
out = Path(a.out); (out / "tables").mkdir(parents=True, exist_ok=True)


def load(o):
    if a.dataset == "pmdata":
        from dpaudit.pmdata import load_pmdata
        return load_pmdata(a.root, o)
    if a.dataset == "crosscheck":
        from dpaudit.crosscheck import load_crosscheck
        return load_crosscheck(a.root, o)
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lifesnaps_profile.py")).read()
    ns = {"__name__": "ls"}
    exec(src.split("\nap = argparse.ArgumentParser()")[0], ns)
    return ns["build"](a.root, o)[0]


T = {}
for o in outcomes:
    df = None
    for split in ["TP", "SW"]:
        for s in range(a.seeds):
            f = out / "tables" / f"{a.dataset}_{o}_{split}_s{s}.pkl"
            if not f.exists():
                if df is None:
                    df = load(o).dropna(subset=["y"])
                run_profile(df, split, "ridge", seed=s)[["pid", "y", "L2", "C"]].to_pickle(f)
                print("fit", o, split, s, flush=True)
            T[(o, split, s)] = pd.read_pickle(f)

rng = np.random.default_rng(0)
res = {"dataset": a.dataset, "bodily": sorted(bod), "affective": sorted(aff), "B": a.B, "contrast": {}, "r1": {}}
for split in ["TP", "SW"]:
    keys = [(o, s) for o in outcomes for s in range(a.seeds)]
    pids = np.array(sorted(set().union(*[set(T[(o, split, s)].pid) for o, s in keys])))
    idx = {k: {p: np.flatnonzero(T[(k[0], split, k[1])].pid.to_numpy() == p) for p in pids} for k in keys}

    def stats(pick):
        w, m = {}, {}
        for o, s in keys:
            t = T[(o, split, s)]
            ix = np.concatenate([idx[(o, s)][p] for p in pick]) if pick is not None else np.arange(len(t))
            pid, y = t.pid.to_numpy()[ix], t.y.to_numpy(float)[ix]
            w[(o, s)] = within_ccc(pid, y, t.L2.to_numpy(float)[ix])
            m[(o, s)] = w[(o, s)] - within_ccc(pid, y, t.C.to_numpy(float)[ix])
        return w, m

    def contrast(w, sets):
        per_seed = [np.nanmean([w[(o, s)] for o in sets[0]]) - np.nanmean([w[(o, s)] for o in sets[1]]) for s in range(a.seeds)]
        return float(np.mean(per_seed))

    variants = {"main": (sorted(bod), sorted(aff))}
    if a.dataset == "pmdata":
        variants["readiness_as_affective"] = (sorted(bod), sorted(aff) + extra)
    w0, m0 = stats(None)
    draws_w, draws_m = [], []
    for _ in range(a.B):
        w, m = stats(pids[rng.integers(0, len(pids), len(pids))])
        draws_w.append(w); draws_m.append(m)
    for name, sets in variants.items():
        d = np.array([contrast(w, sets) for w in draws_w]); d = d[np.isfinite(d)]
        res["contrast"][f"{split}_{name}"] = {"diff": contrast(w0, sets), "ci": list(np.percentile(d, [2.5, 97.5])),
                                             "p_one_sided": float((d <= 0).mean()),
                                             "bodily_mean": float(np.mean([np.nanmean([w0[(o, s)] for o in sets[0]]) for s in range(a.seeds)])),
                                             "affective_mean": float(np.mean([np.nanmean([w0[(o, s)] for o in sets[1]]) for s in range(a.seeds)]))}
    for o in outcomes:
        for s in range(a.seeds):
            dw = np.array([w[(o, s)] for w in draws_w]); dm = np.array([m[(o, s)] for m in draws_m])
            pw, pm = float(np.mean(dw[np.isfinite(dw)] <= 0)), float(np.mean(dm[np.isfinite(dm)] <= 0))
            res["r1"][f"{o}_{split}_s{s}"] = {"within_ccc": w0[(o, s)], "margin": m0[(o, s)], "p_within": pw, "p_margin": pm,
                                             "p_r1": max(pw, pm)}

(out / f"contrast_{a.dataset}.json").write_text(json.dumps(res, indent=1, default=float))
for k, v in res["contrast"].items():
    print(a.dataset, k, f"bodily {v['bodily_mean']:.3f} affective {v['affective_mean']:.3f} diff {v['diff']:+.3f} "
          f"CI [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] p {v['p_one_sided']:.3f}")
