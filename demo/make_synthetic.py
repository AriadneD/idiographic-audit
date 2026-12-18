#!/usr/bin/env python3
"""Write two synthetic cohorts in the long CSV format the profile reads (pid, date, y, f_*).

identity_only.csv : sensor features encode who each person is (their usual level) but carry no
                    information about day-to-day change. A sound evaluation should report nomothetic
                    signal on shared participants and NO idiographic signal.
with_change.csv   : weaker identity coding plus a planted within-person signal. The profile should detect it.
reversal.csv      : strong identity coding plus a within-person signal that loads on the features with
                    different signs. A pooled model learns the between-person direction and tracks change
                    backwards (negative idiographic CCC): the group-to-individual failure.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dpaudit.simulate import simulate

out = Path(__file__).resolve().parent / "data"; out.mkdir(exist_ok=True)
common = dict(n_people=60, n_days=40, label_icc=0.65, ar1=0.4, between_coupling=1.0, missing_rate=0.1, seed=7)
simulate(within_signal=0.0, **common).drop(columns=["platform"]).to_csv(out / "identity_only.csv", index=False)
simulate(within_signal=0.6, **{**common, "between_coupling": 0.2}).drop(columns=["platform"]).to_csv(out / "with_change.csv", index=False)
simulate(within_signal=0.6, **common).drop(columns=["platform"]).to_csv(out / "reversal.csv", index=False)
print("wrote", sorted(p.name for p in out.glob("*.csv")))
