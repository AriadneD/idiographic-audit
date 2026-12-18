import sys, warnings, numpy as np, pandas as pd; warnings.filterwarnings("ignore"); sys.path.insert(0, ".")
import extra_metrics as em
from dpaudit.profile import run_profile, within_ccc
src, oc, root, embp, sp = sys.argv[1:6]
od, _ = em.load(src, oc, root, "."); od = od.dropna(subset=["y"])[["pid", "date", "y"]]
df = pd.read_pickle(embp).drop(columns=["y"], errors="ignore").merge(od, on=["pid", "date"])
df = df[["pid", "date", "y"] + [c for c in df.columns if c.startswith("f_")]]; out = []
for s in range(3):
    t = run_profile(df, sp, "ridge", seed=s).dropna(subset=["L2", "C"])
    pid, y, P, Q = t.pid.to_numpy(), t.y.to_numpy(float), t.L2.to_numpy(float), t.C.to_numpy(float)
    grp = [np.flatnonzero(pid == u) for u in np.unique(pid)]; rng = np.random.default_rng(s); w = []; m = []
    for _ in range(1000):
        ix = np.concatenate([grp[i] for i in rng.integers(0, len(grp), len(grp))])
        a = within_ccc(pid[ix], y[ix], P[ix]); w.append(a); m.append(a - within_ccc(pid[ix], y[ix], Q[ix]))
    out.append(max(np.mean(np.array(w) <= 0), np.mean(np.array(m) <= 0)))
print(src, oc, sp, out, "median", float(np.median(out)))
