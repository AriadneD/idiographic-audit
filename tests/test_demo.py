"""Smoke test: the profile separates identity-only signal from planted within-person signal."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dpaudit.simulate import simulate
from dpaudit.profile import run_profile, evaluate_profile


def _profile(within, coupling):
    d = simulate(n_people=40, n_days=30, label_icc=0.65, ar1=0.4, between_coupling=coupling,
                 within_signal=within, missing_rate=0.1, seed=7).drop(columns=["platform"])
    return evaluate_profile(run_profile(d, "TP", "ridge", seed=0), lambda y: y <= 0, B=100, seed=0)


def test_identity_only_not_detected():
    r = _profile(0.0, 1.0)
    assert r["L2_CCC"] > 0.3 and not r["R1_within_detected"]


def test_planted_change_detected():
    assert _profile(0.6, 0.2)["R1_within_detected"]
