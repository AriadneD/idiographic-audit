#!/usr/bin/env python3
"""Mac-side, resumable: Chronos-2 embeddings for LifeSnaps and GLOBEM, then the profile on them. Summaries only.
Usage: fm_mac.py embed <name> <seconds>   |   fm_mac.py profile <jobs.txt> <seconds>"""
import os
import json, pickle, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore"); sys.path.insert(0, ".")
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
W = Path("/tmp/fm_work"); W.mkdir(exist_ok=True)
OUT = Path(os.environ.get("OUT_DIR", "results")) / "fm"; OUT.mkdir(parents=True, exist_ok=True)

def base_frame(name):
    if name == "lifesnaps":
        import extra_metrics as em
        df = em.load("lifesnaps", "tired", str(Path(os.environ.get("LIFESNAPS_DIR", "data/lifesnaps"))), ".")[0]
        return df.drop(columns=["y"]), 14
    d = pickle.load(open(Path(os.environ.get("GLOBEM_CACHE", "data/globem_cache")) / f"{name}.pkl", "rb"))
    return d[["pid", "date"] + [c for c in d.columns if c.startswith("f_")]], 4

def embed(name, budget):
    t0 = time.time(); wf = W / f"{name}_wins.npy"; ef = W / f"{name}_emb.npy"; kf = W / f"{name}_keys.pkl"
    if not wf.exists():
        df, Wn = base_frame(name); df = df.sort_values(["pid", "date"]).reset_index(drop=True)
        f = [c for c in df.columns if c.startswith("f_")]
        X = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(df[f]))
        Z = PCA(n_components=8, random_state=0).fit_transform(X)
        wins = np.zeros((len(df), 8, Wn), np.float32)
        for _, idx in df.groupby("pid").groups.items():
            idx = np.asarray(idx); z = Z[idx]
            for j, row in enumerate(idx):
                seg = z[max(0, j - Wn + 1): j + 1]
                if len(seg) < Wn: seg = np.vstack([np.repeat(seg[:1], Wn - len(seg), 0), seg])
                wins[row] = seg.T
        np.save(wf, wins); df[["pid", "date"]].to_pickle(kf); np.save(ef, np.full((len(df), 768), np.nan, np.float32))
    import torch; from chronos import BaseChronosPipeline
    torch.set_num_threads(4); p = BaseChronosPipeline.from_pretrained("/tmp/chronos2", device_map="cpu")
    wins = np.load(wf); emb = np.load(ef)
    todo = np.flatnonzero(np.isnan(emb[:, 0]))
    for s in range(0, len(todo), 128):
        if time.time() - t0 > budget: break
        ix = todo[s:s + 128]; e = p.embed(torch.from_numpy(wins[ix])); e = e[0] if isinstance(e, tuple) else e
        emb[ix] = np.stack([x.float().mean(dim=(0, 1)).numpy() for x in e]); np.save(ef, emb)
    print(name, "remaining", int(np.isnan(emb[:, 0]).sum()), "of", len(emb))

def frame_for(source, outcome):
    if source == "lifesnaps":
        import extra_metrics as em
        od, low = em.load("lifesnaps", outcome, str(Path(os.environ.get("LIFESNAPS_DIR", "data/lifesnaps"))), "."); key = "lifesnaps"
        od = od.dropna(subset=["y"])[["pid", "date", "y"]]
    else:
        inst, oc = outcome.split(":"); key = inst
        d = pickle.load(open(Path(os.environ.get("GLOBEM_CACHE", "data/globem_cache")) / f"{inst}.pkl", "rb"))
        od = d[["pid", "date"]].assign(y=d[f"y_{oc}"]).dropna(subset=["y"]); low = None
    keys = pd.read_pickle(W / f"{key}_keys.pkl"); emb = np.load(W / f"{key}_emb.npy")
    E = pd.concat([keys.reset_index(drop=True), pd.DataFrame(emb, columns=[f"f_fm_{i}" for i in range(768)])], axis=1)
    return E.merge(od, on=["pid", "date"], how="inner"), low

def profile(jobs, budget):
    from dpaudit.profile import run_profile, evaluate_profile
    t0 = time.time()
    for source, outcome, split, seed in [l.split() for l in open(jobs) if l.strip()]:
        fn = OUT / f"{source}_{outcome}_{split}_s{seed}.json"
        if fn.exists(): continue
        if time.time() - t0 > budget: break
        df, low = frame_for(source, outcome)
        if low is None: low = lambda y: y >= np.nanmedian(y)  # noqa: E731 (event rule unused by R1/R2)
        r = evaluate_profile(run_profile(df, split, "ridge", seed=int(seed)), low, B=1000, seed=int(seed))
        keep = {k: r[k] for k in ["n_rows", "n_participants", "L2_within_CCC", "L2_within_CCC_ci", "L2_minus_C_within_ci",
                                  "L2_between_CCC", "L2_between_CCC_ci", "R1_within_detected", "R2_between_detected", "L2_CCC"]}
        keep.update(source=source, outcome=outcome, split=split, seed=int(seed), model="chronos-2")
        fn.write_text(json.dumps(keep, indent=1, default=float)); print(fn.name, round(r["L2_within_CCC"], 3), r["R1_within_detected"], flush=True)

if __name__ == "__main__":
    embed(sys.argv[2], float(sys.argv[3])) if sys.argv[1] == "embed" else profile(sys.argv[2], float(sys.argv[3]))
