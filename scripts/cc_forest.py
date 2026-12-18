#!/usr/bin/env python3
"""Random-forest arm of the CrossCheck profile, computed in cached pieces.

Same rows, splits, learner (dpaudit.profile 'forest': 150 trees, min_samples_leaf tuned by inner grouped 3-fold
search, fixed random_state) and shuffled control as run_profile. The sensing-plus-history predictor (L3) is not
fitted for the forest arm; readings R1 (idiographic) and R2 (nomothetic, subject-wise) do not use it.
On the temporal split the inner search and the forest are deterministic, so L2 is fitted once and reused by all seeds.

piece mode:    cc_forest.py piece ITEM SPLIT MODEL SEED      (MODEL = L2 or C)
evaluate mode: cc_forest.py evaluate
"""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore"); sys.path.insert(0, ".")
from dpaudit.audit import add_history
from dpaudit.data import feature_columns, shuffle_days_within_person
from dpaudit.profile import MIN_HISTORY, _split_indices, _fit_predict, learners, within_ccc, between_ccc, boot_ci
from dpaudit.crosscheck import load_crosscheck, ITEMS

OUT = Path("results/cc_forest_v2"); OUT.mkdir(parents=True, exist_ok=True)


def frame(item, seed):
    df = load_crosscheck("data/crosscheck", item).dropna(subset=["y"])
    d = add_history(df); d = d[d["n_prior"] >= MIN_HISTORY].reset_index(drop=True)
    fcols = feature_columns(df)
    shuf = add_history(shuffle_days_within_person(df, seed=seed + 1))
    shuf = shuf.set_index(["pid", "date"]).loc[pd.MultiIndex.from_frame(d[["pid", "date"]]), fcols].reset_index(drop=True)
    return d, fcols, shuf


def piece(item, split, model, seed):
    f = OUT / f"{item}_{split}_{model}_s{seed}.npy"
    if f.exists():
        return
    d, fcols, shuf = frame(item, seed)
    est, grid = learners()["forest"]
    X = d[fcols] if model == "L2" else shuf
    p = np.full(len(d), np.nan)
    for tr, te in _split_indices(d, split, seed):
        p[te] = _fit_predict(est, grid, X.iloc[tr], d["y"].to_numpy()[tr], d["pid"].to_numpy()[tr], X.iloc[te], seed)
    np.save(f, p); print("done", f.name, flush=True)


def evaluate():
    res = {}
    for item in ITEMS:
        d, _, _ = frame(item, 0)
        pid, y = d["pid"].to_numpy(), d["y"].to_numpy(float)
        for split in ["TP", "SW"]:
            seeds = []
            for s in range(3):
                l2 = np.load(OUT / f"{item}_{split}_L2_s{0 if split == 'TP' else s}.npy"); c = np.load(OUT / f"{item}_{split}_C_s{s}.npy")
                ok = np.isfinite(l2) & np.isfinite(c); P, Q, Y, G = l2[ok], c[ok], y[ok], pid[ok]
                w_ci = boot_ci(G, lambda ix: within_ccc(G[ix], Y[ix], P[ix]), 1000, s)
                m_ci = boot_ci(G, lambda ix: within_ccc(G[ix], Y[ix], P[ix]) - within_ccc(G[ix], Y[ix], Q[ix]), 1000, s)
                r = {"within_ccc": within_ccc(G, Y, P), "within_ci": w_ci, "margin_ci": m_ci, "R1": bool(w_ci[0] > 0 and m_ci[0] > 0)}
                if split == "SW":
                    b_ci = boot_ci(G, lambda ix: between_ccc(G[ix], Y[ix], P[ix]), 1000, s)
                    r.update({"between_ccc": between_ccc(G, Y, P), "between_ci": b_ci, "R2": bool(b_ci[0] > 0)})
                seeds.append(r)
            res[f"{item}_{split}"] = {"seeds": seeds, "R1_detected": sum(x["R1"] for x in seeds) >= 2,
                                      **({"R2_detected": sum(x["R2"] for x in seeds) >= 2} if split == "SW" else {})}
            print(item, split, "R1", res[f"{item}_{split}"]["R1_detected"], [round(x["within_ccc"], 4) for x in seeds], flush=True)
    (OUT / "forest_summary.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    if sys.argv[1] == "piece":
        piece(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]))
    else:
        evaluate()
