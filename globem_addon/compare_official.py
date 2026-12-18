#!/usr/bin/env python3
"""Compare GLOBEM's official algorithms with the history-only baseline (same split, same metric code).

Run from the GLOBEM repository root after the evaluations finish:
    python compare_official.py
Reads evaluation_output/evaluation_single_dataset_within_user/dep_weekly/*.pkl and writes
history_vs_official.csv and history_vs_official.md (summary statistics only).
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

FOLDER = Path("evaluation_output/evaluation_single_dataset_within_user/dep_weekly")


def _mean(v):
    try:
        return float(np.mean(v))
    except Exception:  # noqa: BLE001
        return np.nan


def main():
    rows = []
    for f in sorted(FOLDER.glob("*.pkl")):
        res = pickle.load(open(f, "rb"))["results_repo"]["dep_weekly"]
        df = pd.DataFrame(res).T
        for ds, r in df.iterrows():
            rows.append({"algorithm": f.stem, "dataset": ds,
                         "balanced_accuracy": _mean(r.get("test_balanced_acc")),
                         "roc_auc": _mean(r.get("test_roc_auc"))})
    if not rows:
        raise SystemExit(f"no result files in {FOLDER}")
    t = pd.DataFrame(rows)
    ba = t.pivot(index="algorithm", columns="dataset", values="balanced_accuracy")
    auc = t.pivot(index="algorithm", columns="dataset", values="roc_auc")
    hist = [a for a in ba.index if a.startswith("ml_history")]
    sensing = [a for a in ba.index if not a.startswith("ml_history")]

    lines = ["# Official GLOBEM algorithms vs history-only baseline", "",
             "Same split (GLOBEM single_within_user: each person's last 20% of weeks are test) and the same",
             "metric code (utils_ml.results_report_sklearn). Values are test balanced accuracy.", "",
             ba.round(3).to_markdown(), "", "ROC AUC:", "", auc.round(3).to_markdown(), ""]
    if "ml_history_rate" in ba.index and sensing:
        best = ba.loc[sensing].max()
        best_name = ba.loc[sensing].idxmax()
        cmp = pd.DataFrame({"history_rate": ba.loc["ml_history_rate"], "best_official": best,
                            "best_official_algorithm": best_name,
                            "history_minus_best": ba.loc["ml_history_rate"] - best})
        lines += ["## History-only (rate) vs best official algorithm per dataset", "", cmp.round(3).to_markdown(), ""]
        cmp.to_csv("history_vs_best_official.csv")
    t.to_csv("history_vs_official.csv", index=False)
    Path("history_vs_official.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if hist:
        print(f"history baselines found: {hist}")


if __name__ == "__main__":
    main()
