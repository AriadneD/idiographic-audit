import sys, warnings, numpy as np; warnings.filterwarnings("ignore"); sys.path.insert(0, ".")
import extra_metrics as em
from dpaudit.profile import run_profile, within_ccc
FAM = {"sleep": ["f_minutes_asleep", "f_time_in_bed", "f_sleep_efficiency", "f_bedtime_h", "f_overall_score", "f_deep_sleep_in_minutes", "f_restlessness"]}
src, oc, var, sp, root, B = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6])
df, _ = em.load(src, oc, root, ".")
if var.startswith("win"):
    from dpaudit.crosscheck import load_crosscheck; df = load_crosscheck(root, oc, window_days=int(var[3:]))
else: df = df[["pid", "date", "y"] + FAM[var[4:]]]
df = df.dropna(subset=["y"]); out = []
for s in range(3):
    t = run_profile(df, sp, "ridge", seed=s).dropna(subset=["L2", "C"])
    pid, y, P, Q = t.pid.to_numpy(), t.y.to_numpy(float), t.L2.to_numpy(float), t.C.to_numpy(float)
    grp = [np.flatnonzero(pid == u) for u in np.unique(pid)]; rng = np.random.default_rng(s); w = []; m = []
    for _ in range(B):
        ix = np.concatenate([grp[i] for i in rng.integers(0, len(grp), len(grp))])
        a = within_ccc(pid[ix], y[ix], P[ix]); w.append(a); m.append(a - within_ccc(pid[ix], y[ix], Q[ix]))
    out.append(max((np.sum(np.array(w) <= 0) + 1) / (B + 1), (np.sum(np.array(m) <= 0) + 1) / (B + 1)))
print(src, oc, var, sp, [round(x, 5) for x in out], "median", round(float(np.median(out)), 5), flush=True)
