#!/usr/bin/env python3
"""Run the validity profile on a long-format CSV and print the readings.

Usage: python demo/run_demo.py demo/data/identity_only.csv [--B 300]
Readings (ridge, one seed):
  pooled CCC        what a standard leaderboard reports
  nomothetic CCC    agreement of person means (who is higher); read only on held-out participants (SW)
  idiographic CCC   agreement of departures from each person's own mean (when they are higher)
  R1  idiographic CCC and its margin over the time-shuffled control both have 95% lower bounds > 0
  R2  nomothetic CCC lower bound > 0 on held-out participants
  R1-block  as R1, against a control shuffled only within 7-day blocks (day-level, not trend-level, information)
  R3  sensing + history beats a history-only model with the same history inputs
"""
import argparse, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from dpaudit.data import validate
from dpaudit.profile import run_profile, evaluate_profile
import ctrl_profile as cp

ap = argparse.ArgumentParser(); ap.add_argument("csv"); ap.add_argument("--B", type=int, default=300); ap.add_argument("--block_days", type=int, default=7)
a = ap.parse_args()
df = pd.read_csv(a.csv, parse_dates=["date"])
low = lambda y: y <= pd.Series(y).quantile(0.25)  # noqa: E731  event = person-days in the bottom quarter
print(f"{Path(a.csv).name}: {df['pid'].nunique()} participants, {len(df)} rows\n")
print(f"{'split':<6}{'pooled':>9}{'nomoth.':>9}{'idiogr.':>9}{'shuffled':>10}  R1     R2     R1-block R3")
for split in ["TP", "SW"]:
    r = evaluate_profile(run_profile(df, split, "ridge", seed=0), low, B=a.B, seed=0)
    c = cp.evaluate(cp.run(df, split, 0, a.block_days), a.B, 0)
    r2 = str(r["R2_between_detected"]) if split == "SW" else "n/a"
    print(f"{split:<6}{r['L2_CCC']:>9.3f}{r['L2_between_CCC']:>9.3f}{r['L2_within_CCC']:>9.3f}{r['C_within_CCC']:>10.3f}  "
          f"{str(r['R1_within_detected']):<7}{r2:<7}{str(c['R1_block']):<9}{c['R3_fair']}")
print("\nTP = temporal split (shared participants); SW = subject-wise split (held-out participants).")
