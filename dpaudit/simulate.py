"""Synthetic digital-phenotyping cohorts with KNOWN within- and between-person structure.

Used to check that the audit recovers what was planted before running it on real data.

Label model (per person i, day t):
    y_it = mu_i + e_it,  mu_i ~ N(0, icc),  e_it ~ AR(1) with stationary variance (1 - icc)
Feature model (feature j):
    x_ijt = fingerprint_ij + between_coupling * w_j * mu_i/sd(mu)
            + within_signal * v_j * e_it/sd(e) + noise
`within_signal = 0` means features carry NO information about day-to-day change:
any apparent skill must come from knowing who the person is.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def simulate(n_people: int = 150, n_days: int = 30, n_features: int = 12,
             label_icc: float = 0.7, ar1: float = 0.5,
             within_signal: float = 0.0, between_coupling: float = 0.5,
             n_signal_features: int = 4, fingerprint_sd: float = 1.0,
             missing_rate: float = 0.25, platform_shift: float = 0.8,
             likert_max: int | None = None, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sb, sw = np.sqrt(label_icc), np.sqrt(1 - label_icc)
    mu = rng.normal(0, sb, n_people)

    # AR(1) within-person states with stationary sd = sw
    e = np.empty((n_people, n_days))
    e[:, 0] = rng.normal(0, sw, n_people)
    innov = sw * np.sqrt(1 - ar1 ** 2)
    for t in range(1, n_days):
        e[:, t] = ar1 * e[:, t - 1] + rng.normal(0, innov, n_people)
    y = mu[:, None] + e

    w = np.zeros(n_features); w[:n_signal_features] = rng.choice([-1, 1], n_signal_features)
    v = np.zeros(n_features); v[:n_signal_features] = rng.choice([-1, 1], n_signal_features)
    fingerprint = rng.normal(0, fingerprint_sd, (n_people, n_features))
    platform = rng.choice(["ios", "android"], n_people)
    plat_vec = np.where(platform == "android", platform_shift, 0.0)
    plat_feats = rng.random(n_features) < 0.4  # platform artifact hits ~40% of features

    person_missing = np.clip(rng.beta(2, 2 / max(missing_rate, 1e-3) - 2, n_people), 0, 0.9) \
        if missing_rate > 0 else np.zeros(n_people)

    rows = []
    start = pd.Timestamp("2026-01-05")
    for i in range(n_people):
        for t in range(n_days):
            x = (fingerprint[i]
                 + between_coupling * w * mu[i] / sb
                 + within_signal * v * e[i, t] / sw
                 + rng.normal(0, 1, n_features)
                 + plat_vec[i] * plat_feats)
            x[rng.random(n_features) < person_missing[i]] = np.nan
            yy = y[i, t]
            if likert_max is not None:
                yy = float(np.clip(np.round((yy + 2) / 4 * likert_max), 0, likert_max))
            rows.append({"pid": f"P{i:03d}", "date": start + pd.Timedelta(days=t), "y": yy,
                         "platform": platform[i],
                         **{f"f_x{j:02d}": x[j] for j in range(n_features)}})
    return pd.DataFrame(rows)


SCENARIOS = {
    # Features fingerprint people and track their usual level, but not their change.
    "identity_only": dict(within_signal=0.0, between_coupling=0.5),
    # Features also carry real day-to-day (within-person) signal.
    "change_signal": dict(within_signal=0.6, between_coupling=0.5),
}
