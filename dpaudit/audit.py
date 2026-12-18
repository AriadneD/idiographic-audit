"""Core audit: protocol, predictors, controls and metrics.

Protocol (forward-chaining, mirrors "history in context, predict a held-out day"):
  * For each person, a row is a prediction target once the person has at least
    `min_history` earlier labeled rows. Predictors may use only that person's
    earlier rows plus data from OTHER people.
  * Models that are trained use grouped K-fold by person, so a person's rows are
    never in the training data for that person's own predictions.

Question the audit answers: does a predictor track a person's CHANGE over time,
or does it mostly recover WHO the person is (their usual level)?
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from .data import feature_columns, shuffle_days_within_person

REF = "history_only"  # the bar sensing must clear: the person's own label history
HIST_COLS = ["pm_hist", "last_y"]


# --------------------------------------------------------------------------
# History features (strictly prior rows only)
# --------------------------------------------------------------------------
def add_history(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["pid", "date"]).reset_index(drop=True).copy()
    g = df.groupby("pid")
    df["n_prior"] = g.cumcount()
    df["pm_hist"] = g["y"].transform(lambda s: s.shift(1).expanding().mean())
    df["last_y"] = g["y"].shift(1)
    # Running mean of each feature over strictly earlier rows (NaN-aware, vectorized).
    fcols = feature_columns(df)
    if fcols:
        prev = g[fcols].shift(1)
        num = prev.fillna(0.0).groupby(df["pid"]).cumsum()
        den = prev.notna().astype(float).groupby(df["pid"]).cumsum()
        hist = (num / den.where(den > 0)).add_prefix("h")
        df = pd.concat([df, hist], axis=1)
    return df


# --------------------------------------------------------------------------
# Predictors
# --------------------------------------------------------------------------
def _ridge(alpha: float = 10.0):
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                         StandardScaler(), Ridge(alpha=alpha))


def _deviations(df: pd.DataFrame) -> pd.DataFrame:
    fcols = feature_columns(df)
    dev = pd.DataFrame({c: df[c] - df["h" + c] for c in fcols}, index=df.index)
    return dev.fillna(0.0)


def predict_all(df: pd.DataFrame, min_history: int = 3, n_folds: int = 5,
                seed: int = 0, clip: tuple[float, float] | None = None) -> pd.DataFrame:
    """Return a frame of target rows with one prediction column per built-in predictor."""
    df = add_history(df)
    fcols = feature_columns(df)
    is_target = df["n_prior"] >= min_history
    tgt = df[is_target].copy()

    empty = lambda: pd.Series(np.nan, index=tgt.index)  # noqa: E731
    preds = {
        "population_mean": empty(),
        "person_mean": tgt["pm_hist"],
        "last_value": tgt["last_y"],
        "history_only": empty(),
        "sensor_population": empty(),
        "sensor_plus_history": empty(),
        "sensor_within_person": empty(),
    }

    pids = df["pid"].unique()
    k = min(n_folds, len(pids))
    rng = np.random.default_rng(seed)
    perm = {p: i for i, p in enumerate(rng.permutation(pids))}
    groups = df["pid"].map(perm)
    gkf = GroupKFold(n_splits=k)
    dev_all = _deviations(df)

    for tr_idx, te_idx in gkf.split(df, groups=groups):
        tr = df.iloc[tr_idx]
        te_t = df.iloc[te_idx]
        te_t = te_t[te_t["n_prior"] >= min_history]
        if te_t.empty:
            continue
        # population mean of other people
        preds["population_mean"].loc[te_t.index] = tr["y"].mean()
        # classic sensing model: raw features -> label, trained on other people
        m = _ridge().fit(tr[fcols], tr["y"])
        preds["sensor_population"].loc[te_t.index] = m.predict(te_t[fcols])
        tr_t = tr[tr["n_prior"] >= min_history]
        # history-only reference: person mean + yesterday's label, weights learned on other people
        mh = _ridge(alpha=1.0).fit(tr_t[HIST_COLS], tr_t["y"])
        h_tr = mh.predict(tr_t[HIST_COLS])
        preds["history_only"].loc[te_t.index] = mh.predict(te_t[HIST_COLS])
        # what an agent with history in context effectively has: features + label history
        cols = fcols + HIST_COLS
        m3 = _ridge().fit(tr_t[cols], tr_t["y"])
        preds["sensor_plus_history"].loc[te_t.index] = m3.predict(te_t[cols])
        # within-person model: history prediction + feature deviations -> residual
        m2 = _ridge().fit(dev_all.loc[tr_t.index], tr_t["y"] - h_tr)
        preds["sensor_within_person"].loc[te_t.index] = (
            mh.predict(te_t[HIST_COLS]) + m2.predict(dev_all.loc[te_t.index]))

    out = tgt[["pid", "date", "y", "pm_hist"]].copy()
    for name, s in preds.items():
        out[name] = s.clip(*clip) if clip else s
    return out


def run_with_controls(df: pd.DataFrame, min_history: int = 3, seed: int = 0,
                      clip=None) -> pd.DataFrame:
    """Built-in predictors on real data, plus sensing predictors on shuffled-day data."""
    real = predict_all(df, min_history=min_history, seed=seed, clip=clip)
    shuf = predict_all(shuffle_days_within_person(df, seed=seed + 1),
                       min_history=min_history, seed=seed, clip=clip)
    key = ["pid", "date"]
    sens = ["sensor_population", "sensor_plus_history", "sensor_within_person"]
    s = shuf[key + sens].rename(columns={c: f"{c} [shuffled days]" for c in sens})
    return real.merge(s, on=key, how="left")


def attach_external(pred_table: pd.DataFrame, name: str, path: str) -> pd.DataFrame:
    """Merge predictions from an outside system (e.g., an LLM agent): CSV with pid, date, pred."""
    ext = pd.read_csv(path)
    ext["pid"] = ext["pid"].astype(str)
    ext["date"] = pd.to_datetime(ext["date"])
    ext = ext[["pid", "date", "pred"]].rename(columns={"pred": name})
    return pred_table.merge(ext, on=["pid", "date"], how="left")


# --------------------------------------------------------------------------
# Dataset-level diagnostics
# --------------------------------------------------------------------------
def icc1(values: pd.Series, groups: pd.Series) -> float:
    """One-way random-effects ICC(1): share of variance that is between people."""
    d = pd.DataFrame({"v": values, "g": groups}).dropna()
    sizes = d.groupby("g").size()
    d = d[d["g"].isin(sizes[sizes >= 2].index)]
    if d["g"].nunique() < 2:
        return float("nan")
    k, N = d["g"].nunique(), len(d)
    grand = d["v"].mean()
    stats = d.groupby("g")["v"].agg(["mean", "count"])
    ssb = (stats["count"] * (stats["mean"] - grand) ** 2).sum()
    ssw = ((d["v"] - d.groupby("g")["v"].transform("mean")) ** 2).sum()
    msb, msw = ssb / (k - 1), ssw / (N - k)
    n0 = (N - (stats["count"] ** 2).sum() / N) / (k - 1)
    denom = msb + (n0 - 1) * msw
    return float((msb - msw) / denom) if denom > 0 else float("nan")


def identity_decodability(df: pd.DataFrame, max_people: int = 100, seed: int = 0) -> dict:
    """How well a single day's features identify the person (the 'fingerprint' risk)."""
    fcols = feature_columns(df)
    counts = df.groupby("pid").size()
    keep = counts[counts >= 5].index
    rng = np.random.default_rng(seed)
    if len(keep) > max_people:
        keep = rng.choice(keep, max_people, replace=False)
    d = df[df["pid"].isin(keep)]
    if d["pid"].nunique() < 2:
        return {"accuracy": float("nan"), "chance": float("nan"), "n_people": int(d["pid"].nunique())}
    clf = make_pipeline(SimpleImputer(strategy="median"),
                        RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1))
    acc = cross_val_score(clf, d[fcols], d["pid"],
                          cv=StratifiedKFold(5, shuffle=True, random_state=seed)).mean()
    return {"accuracy": float(acc), "chance": 1.0 / d["pid"].nunique(), "n_people": int(d["pid"].nunique())}


def dataset_diagnostics(df: pd.DataFrame) -> dict:
    fcols = feature_columns(df)
    feat_iccs = [icc1(df[c], df["pid"]) for c in fcols]
    out = {
        "n_people": int(df["pid"].nunique()),
        "n_rows": int(len(df)),
        "label_icc": icc1(df["y"], df["pid"]),
        "median_feature_icc": float(np.nanmedian(feat_iccs)) if feat_iccs else float("nan"),
        "feature_missing_rate": float(df[fcols].isna().mean().mean()),
    }
    out.update({f"identity_{k}": v for k, v in identity_decodability(df).items()})
    return out


# --------------------------------------------------------------------------
# Metrics with person-clustered bootstrap
# --------------------------------------------------------------------------
@dataclass
class _Boot:
    groups: list = field(default_factory=list)

    @classmethod
    def from_pids(cls, pids: pd.Series):
        return cls([np.asarray(ix) for ix in pids.groupby(pids).indices.values()])

    def samples(self, fn, B: int = 1000, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        vals = []
        for _ in range(B):
            pick = rng.integers(0, len(self.groups), len(self.groups))
            v = fn(np.concatenate([self.groups[i] for i in pick]))
            if np.isfinite(v):
                vals.append(v)
        return np.asarray(vals)

    def ci(self, fn, B: int = 1000, seed: int = 0):
        vals = self.samples(fn, B, seed)
        if len(vals) < 10:
            return float("nan"), float("nan")
        return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

    def ci_p(self, fn, B: int = 1000, seed: int = 0, null_side: str = "ge"):
        """95% interval plus a one-sided bootstrap p-value.

        null_side="ge": p = (#samples >= 0 + 1) / (B + 1), small when the statistic is reliably < 0.
        null_side="le": p = (#samples <= 0 + 1) / (B + 1), small when the statistic is reliably > 0.
        """
        vals = self.samples(fn, B, seed)
        if len(vals) < 10:
            return float("nan"), float("nan"), float("nan")
        k = (vals >= 0).sum() if null_side == "ge" else (vals <= 0).sum()
        return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)),
                float((k + 1) / (len(vals) + 1)))


def _corr(a, b):
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def evaluate(table: pd.DataFrame, B: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Score every prediction column on the rows where all predictors are defined."""
    meta = {"pid", "date", "y", "pm_hist"}
    names = [c for c in table.columns if c not in meta]
    t = table.dropna(subset=names + ["pm_hist"]).reset_index(drop=True)
    y = t["y"].to_numpy()
    h = t[REF].to_numpy()
    boot = _Boot.from_pids(t["pid"])
    ref_err = np.abs(h - y)

    # person-centered quantities for the within/between split
    def centered(v):
        return v - t.groupby("pid")[v.name].transform("mean").to_numpy()

    yc = centered(t["y"])
    rows = []
    for name in names:
        p = t[name].to_numpy()
        err = np.abs(p - y)
        mae = err.mean()
        lo, hi = boot.ci(lambda ix: err[ix].mean(), B, seed)
        d = err - ref_err
        dlo, dhi, p_beat = boot.ci_p(lambda ix: d[ix].mean(), B, seed, "ge")
        # incremental r: does the part of the prediction that differs from the
        # history-only reference line up with what history got wrong?
        inc = _corr(p - h, y - h)
        ilo, ihi = boot.ci(lambda ix: _corr((p - h)[ix], (y - h)[ix]), B, seed)
        pc = centered(t[name])
        per = t.assign(_p=p).groupby("pid").agg(p=("_p", "mean"), y=("y", "mean"))
        # day-level gain: error with shuffled sensing days minus error with real days.
        # Positive means the predictor uses day-specific sensing, not just the person's profile.
        twin = f"{name} [shuffled days]"
        if twin in t.columns:
            g = np.abs(t[twin].to_numpy() - y) - err
            gain = g.mean()
            glo, ghi, p_gain = boot.ci_p(lambda ix: g[ix].mean(), B, seed, "le")
        else:
            gain = glo = ghi = p_gain = float("nan")
        rows.append({
            "day_level_gain": gain, "day_gain_lo": glo, "day_gain_hi": ghi,
            "p_beats_history": p_beat if name != REF else float("nan"),
            "p_day_gain": p_gain,
            "predictor": name,
            "MAE": mae, "MAE_lo": lo, "MAE_hi": hi,
            "dMAE_vs_history": d.mean(), "dMAE_lo": dlo, "dMAE_hi": dhi,
            "beats_history": bool(dhi < 0),
            "incremental_r": inc, "incremental_r_lo": ilo, "incremental_r_hi": ihi,
            "within_person_r": _corr(pc, yc),
            "between_person_r": _corr(per["p"].to_numpy(), per["y"].to_numpy()),
            "within_person_MAE": float(np.abs(pc - yc).mean()),
            "between_person_MAE": float(np.abs(per["p"] - per["y"]).mean()),
        })
    res = pd.DataFrame(rows)
    res.attrs["n_rows"], res.attrs["n_people"] = len(t), t["pid"].nunique()
    return res
