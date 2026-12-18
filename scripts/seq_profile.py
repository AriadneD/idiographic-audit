#!/usr/bin/env python3
"""Sequence-model arm of the validity profile: a small GRU over each participant's recent observations.

Same rows, splits, outcomes and readings as the ridge profile (dpaudit.profile): rows with at least 3
earlier labels; SW = 5-fold GroupKFold over participants, TP = last 30% of each participant's rows.
Input for a target row: the features of the last W observed rows of that participant up to and including
the target row (W = 14 daily, 4 weekly), standardized on training rows, missing values set to 0, plus a
missing-fraction channel, a log day-gap channel and a padding flag. Time-shuffled control (C): the same
model trained on sequences built from each participant's day-permuted features.
Model: 1-layer GRU (32 units) -> linear; Adam (lr 1e-3, weight decay 1e-4), batch 128, up to 40 epochs,
early stopping (patience 5) on 15% of training participants. Predictions clipped to the training-label range.

Usage:
  seq_profile.py --dataset pmdata    --root data/pmdata --outcome mood --split TP --seed 0 --out DIR
  seq_profile.py --dataset lifesnaps --root DIR         --outcome tired --split TP --seed 0 --out DIR
  seq_profile.py --dataset globem    --root CACHE_DIR   --outcome INS-W_2:dep --split TP --seed 0 --out DIR
"""
import argparse, json, os, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dpaudit.audit import add_history  # noqa: E402
from dpaudit.data import feature_columns, shuffle_days_within_person  # noqa: E402
from dpaudit.profile import MIN_HISTORY, _split_indices, boot_ci, within_ccc  # noqa: E402

ap = argparse.ArgumentParser()
for k in ["dataset", "root", "outcome", "split", "out"]:
    ap.add_argument(f"--{k}", required=True)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--B", type=int, default=1000)
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
tag = f"{a.dataset}_{a.outcome.replace(':', '_')}_{a.split}_s{a.seed}"
if (out / f"{tag}.json").exists():
    sys.exit(0)


def load():
    if a.dataset == "pmdata":
        from dpaudit.pmdata import load_pmdata
        return load_pmdata(a.root, a.outcome), 14
    if a.dataset == "crosscheck":
        from dpaudit.crosscheck import load_crosscheck
        return load_crosscheck(a.root, a.outcome), 7
    if a.dataset == "lifesnaps":
        src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lifesnaps_profile.py")).read()
        ns = {"__name__": "ls"}; exec(src.split("\nap = argparse.ArgumentParser()")[0], ns)
        return ns["build"](a.root, a.outcome)[0], 14
    inst, outc = a.outcome.split(":")
    d = pickle.load(open(Path(a.root) / f"{inst}.pkl", "rb"))
    return d.drop(columns=[c for c in d.columns if c.startswith("y_")]).assign(y=d[f"y_{outc}"]), 4


df, W = load()
df = df.dropna(subset=["y"]).sort_values(["pid", "date"]).reset_index(drop=True)
fcols = feature_columns(df)
d = add_history(df)
keep = (d["n_prior"] >= MIN_HISTORY).to_numpy()
d = d[keep].reset_index(drop=True)
rowpos = np.flatnonzero(keep)  # position of each target row in df (df and add_history share sort order)
assert (df.iloc[rowpos][["pid", "date"]].to_numpy() == d[["pid", "date"]].to_numpy()).all() and np.allclose(df["y"].to_numpy()[rowpos], d["y"].to_numpy())
shuf = shuffle_days_within_person(df, seed=a.seed + 1).sort_values(["pid", "date"]).reset_index(drop=True)
pid_all = df["pid"].to_numpy()
start = pd.Series(np.arange(len(df))).groupby(pid_all).transform("min").to_numpy()
gap = np.log1p(df.groupby("pid")["date"].diff().dt.days.fillna(0).clip(lower=0).to_numpy())


def sequences(F, mu, sd):
    Z = (F - mu) / sd
    miss = np.isnan(Z).mean(axis=1, keepdims=True)
    Z = np.nan_to_num(Z, nan=0.0)
    full = np.hstack([Z, miss, gap[:, None], np.ones((len(Z), 1))]).astype(np.float32)
    X = np.zeros((len(rowpos), W, full.shape[1]), np.float32)
    for k, r in enumerate(rowpos):
        lo = max(start[r], r - W + 1)
        X[k, W - (r - lo + 1):] = full[lo:r + 1]
    return X


class GRU(nn.Module):
    def __init__(self, n_in):
        super().__init__(); self.g = nn.GRU(n_in, 32, batch_first=True); self.h = nn.Linear(32, 1); self.dp = nn.Dropout(0.2)

    def forward(self, x):
        return self.h(self.dp(self.g(x)[1][-1])).squeeze(-1)


def fit_predict(X, y, tr, te, groups, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    gtr = np.unique(groups[tr]); val_g = set(rng.choice(gtr, max(1, int(0.15 * len(gtr))), replace=False))
    va = tr[np.isin(groups[tr], list(val_g))]; fit = tr[~np.isin(groups[tr], list(val_g))]
    ym, ys = y[fit].mean(), y[fit].std() + 1e-8
    Xt, yt = torch.from_numpy(X), torch.from_numpy(((y - ym) / ys).astype(np.float32))
    m = GRU(X.shape[2]); opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
    best, state, bad = np.inf, None, 0
    for _ in range(40):
        m.train()
        for b in np.array_split(rng.permutation(fit), max(1, len(fit) // 128)):
            opt.zero_grad(); loss = ((m(Xt[b]) - yt[b]) ** 2).mean(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            v = float(((m(Xt[va]) - yt[va]) ** 2).mean())
        if v < best - 1e-4:
            best, state, bad = v, {k: t.clone() for k, t in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 5:
                break
    m.load_state_dict(state); m.eval()
    with torch.no_grad():
        p = m(Xt[te]).numpy() * ys + ym
    return np.clip(p, y[tr].min(), y[tr].max())


y = d["y"].to_numpy(float); groups = d["pid"].to_numpy()
L2, C = np.full(len(d), np.nan), np.full(len(d), np.nan)
for tr, te in _split_indices(d, a.split, a.seed):
    trrows = rowpos[tr]
    for F, target in [(df[fcols].to_numpy(float), L2), (shuf[fcols].to_numpy(float), C)]:
        mu, sd = np.nanmean(F[trrows], axis=0), np.nanstd(F[trrows], axis=0)
        mu, sd = np.nan_to_num(mu), np.where(np.nan_to_num(sd) > 0, np.nan_to_num(sd), 1.0)
        target[te] = fit_predict(sequences(F, mu, sd), y, tr, te, groups, a.seed)

ok = np.isfinite(L2) & np.isfinite(C)
pid, yy, P2, PC = groups[ok], y[ok], L2[ok], C[ok]
res = {"dataset": a.dataset, "outcome": a.outcome, "split": a.split, "seed": a.seed, "window": W,
       "n_rows": int(ok.sum()), "n_participants": int(len(np.unique(pid))),
       "L2_within_CCC": within_ccc(pid, yy, P2), "C_within_CCC": within_ccc(pid, yy, PC)}
res["L2_within_CCC_ci"] = boot_ci(pid, lambda ix: within_ccc(pid[ix], yy[ix], P2[ix]), a.B, a.seed)
res["L2_minus_C_within_ci"] = boot_ci(pid, lambda ix: within_ccc(pid[ix], yy[ix], P2[ix]) - within_ccc(pid[ix], yy[ix], PC[ix]), a.B, a.seed)
res["R1_within_detected"] = bool(res["L2_within_CCC_ci"][0] > 0 and res["L2_minus_C_within_ci"][0] > 0)
(out / f"{tag}.json").write_text(json.dumps(res, indent=1, default=float))
print(tag, round(res["L2_within_CCC"], 4), [round(v, 4) for v in res["L2_within_CCC_ci"]], "R1", res["R1_within_detected"], flush=True)
