#!/usr/bin/env python3
"""Re-score GLOBEM methods with idiographic metrics (runs on the data owner's machine; writes summary statistics only).

Reads the replication cache (per-row predictions for each method on GLOBEM's past/future split and on held-out
participants) and, if available, the official pipeline's summary pickles, and writes one row per cohort and model:
official balanced accuracy, replication balanced accuracy, pooled and within-person AUROC, idiographic CCC with a
participant-bootstrap interval, and held-out balanced accuracy and nomothetic CCC.
Usage: globem_rescore.py CACHE_DIR [OFFICIAL_DIR] OUT_CSV
"""
import pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dpaudit.globem_protocol import history_scores, split_past_future, split_people_out
from dpaudit.profile import within_ccc, between_ccc, boot_ci

cache = Path(sys.argv[1]); OFF = Path(sys.argv[2]) if len(sys.argv) > 3 else None; outcsv = sys.argv[-1]
offmap = {"Saeb-style": "ml_saeb", "Canzian-style": "ml_canzian", "Farhan-style": "ml_farhan", "Lu-style": "ml_lu", "Wahle-style": "ml_wahle",
          "Wang-style": "ml_wang", "Chikersal-style": "ml_chikersal", "Xu-I-style": "ml_xu_interpretable",
          "history: past rate": "ml_history_rate", "history: last answer": "ml_history_last"}

def within_auroc(pid, y, s):
    v = [roc_auc_score(y[pid == p], s[pid == p]) for p in np.unique(pid) if 0 < y[pid == p].sum() < (pid == p).sum()]
    return (float(np.mean(v)) if v else np.nan), len(v)

rows = []
for inst in ["INS-W_1", "INS-W_2", "INS-W_3", "INS-W_4"]:
    c = cache / f"{inst}_s0"; d2 = pickle.load(open(c / "p2_df.pkl", "rb"))
    tr, te = split_past_future(d2); te = te.reset_index(drop=True)
    hs = history_scores(tr, te).reset_index(drop=True)
    y, pid = te["y"].to_numpy().astype(int), te["pid"].to_numpy()
    M = {"history: past rate": ((hs["person_rate"] >= 0.5).astype(int).to_numpy(), hs["person_rate"].to_numpy(float)),
         "history: last answer": (hs["last_label"].astype(int).to_numpy(), hs["last_label"].to_numpy(float))}
    for f in sorted(c.glob("p2_real_*.pkl")):
        r = pickle.load(open(f, "rb"))
        if r is not None: M[f.stem[8:]] = (np.asarray(r["pred"]).astype(int), np.asarray(r["score"], float))
    _, tel = split_people_out(tr, te.copy(), seed=0); tel = tel.reset_index(drop=True)
    yl, pl = tel["y"].to_numpy().astype(int), tel["pid"].to_numpy()
    for name, (pred, score) in M.items():
        wa, nw = within_auroc(pid, y, score)
        ci = boot_ci(pid, lambda ix: within_ccc(pid[ix], y[ix], score[ix]), 1000, 0)
        off = np.nan
        if OFF is not None and name in offmap and (OFF / f"{offmap[name]}.pkl").exists():
            off = float(pickle.load(open(OFF / f"{offmap[name]}.pkl", "rb"))["results_repo"]["dep_weekly"][inst]["test_balanced_acc"])
        row = dict(cohort=inst, model=name, official_bal_acc=off, bal_acc_shared=balanced_accuracy_score(y, pred),
                   pooled_auroc_shared=roc_auc_score(y, score), within_auroc_shared=wa, within_auroc_n=nw,
                   idiographic_ccc_shared=within_ccc(pid, y, score), idiographic_ccc_lo=ci[0], idiographic_ccc_hi=ci[1])
        fl = c / f"p2_luo_{name}.pkl"
        if fl.exists() and pickle.load(open(fl, "rb")) is not None:
            rl = pickle.load(open(fl, "rb")); sl = np.asarray(rl["score"], float)
            row.update(bal_acc_heldout=balanced_accuracy_score(yl, np.asarray(rl["pred"]).astype(int)),
                       nomothetic_ccc_heldout=between_ccc(pl, yl, sl))
        rows.append(row)
pd.DataFrame(rows).to_csv(outcsv, index=False)
