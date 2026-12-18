#!/usr/bin/env python3
"""Copy a reproducible random fraction of participants from one GLOBEM dataset into a new folder.

    python make_subset.py --src <.../1.1/INS-W_1> --dst <data_raw/INS-W_1> --frac 0.1 --seed 0

Every CSV under FeatureData, SurveyData and ParticipantsInfoData is filtered to the sampled pids.
Large files are streamed in chunks.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--dst", required=True)
ap.add_argument("--frac", type=float, default=0.1)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--only", nargs="*", help="limit to these relative paths, e.g. FeatureData/rapids.csv")
a = ap.parse_args()
src, dst = Path(a.src), Path(a.dst)

pids = pd.read_csv(src / "SurveyData" / "dep_weekly.csv", usecols=["pid"])["pid"].astype(str).unique()
rng = np.random.default_rng(a.seed)
keep = set(rng.choice(np.sort(pids), max(2, int(round(a.frac * len(pids)))), replace=False))
dst.mkdir(parents=True, exist_ok=True)
(dst / "_subset_pids.txt").write_text("\n".join(sorted(keep)) + "\n")

files = [p for sub in ("FeatureData", "SurveyData", "ParticipantsInfoData") for p in sorted((src / sub).glob("*.csv"))]
if a.only:
    files = [p for p in files if str(p.relative_to(src)) in a.only]
for p in files:
    out = dst / p.relative_to(src)
    if out.exists():
        continue
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with open(p) as fh:
        header = fh.readline()                      # keep the original header line exactly
    tmp.write_text(header)
    for ch in pd.read_csv(p, chunksize=20000, low_memory=False, dtype={"pid": str}):
        ch = ch[ch["pid"].astype(str).isin(keep)]
        ch.to_csv(tmp, mode="a", header=False, index=False)
    tmp.rename(out)
    print(f"{p.relative_to(src)} -> {out}", flush=True)
print(f"{len(keep)} of {len(pids)} participants")
