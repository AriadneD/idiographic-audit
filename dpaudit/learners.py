"""Tuned learners and reimplementations of published GLOBEM depression-detection algorithms.

All tuning is nested: an inner 3-fold cross-validation grouped by person, on training rows only.
Reimplementations follow the feature families and model types listed in Xu et al. (2022),
GLOBEM, Appendix B.2.1. Exact hyperparameters were not published, so each is grid-tuned and
named "-style".
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import (AdaBoostClassifier, HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

C_GRID = np.logspace(-3, 3, 7)
FAMILIES = ["f_loc", "f_screen", "f_steps", "f_slp", "f_call", "f_blue", "f_wifi"]


def _lin(model):
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", model)])


def _kbest(model, score_func):
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                     ("sel", SelectKBest(score_func)), ("m", model)])


def _k_grid(n_features):
    ks = sorted({k for k in (10, 25, 50, 100) if k < n_features} | {"all"}, key=lambda k: (k == "all", k))
    return ks


# --------------------------------------------------------------------------
# Generic tuned learners
# --------------------------------------------------------------------------
def regressors(n_features: int) -> dict:
    """(estimator, grid) pairs for P1 (continuous outcome)."""
    return {
        "tuned_ridge": (_lin(Ridge()), {"m__alpha": np.logspace(-2, 4, 7)}),
        "tuned_elastic_net": (_lin(ElasticNet(max_iter=5000)),
                              {"m__alpha": np.logspace(-3, 1, 5), "m__l1_ratio": [0.2, 0.5, 0.8]}),
        "tuned_kbest_ridge": (_kbest(Ridge(), f_regression),
                              {"sel__k": _k_grid(n_features), "m__alpha": np.logspace(-1, 3, 5)}),
        "tuned_boosting": (HistGradientBoostingRegressor(max_iter=200, random_state=0),
                           {"learning_rate": [0.03, 0.1], "max_leaf_nodes": [8, 31], "l2_regularization": [0.0, 1.0]}),
        "tuned_random_forest": (Pipeline([("imp", SimpleImputer(strategy="median")),
                                          ("m", RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=0))]),
                                {"m__min_samples_leaf": [5, 20]}),
    }


def classifiers(n_features: int) -> dict:
    """(estimator, grid) pairs for P2 (binary outcome)."""
    lr = lambda **kw: LogisticRegression(class_weight="balanced", max_iter=3000, **kw)  # noqa: E731
    return {
        "tuned_logistic": (_lin(lr()), {"m__C": C_GRID}),
        "tuned_elastic_net": (_lin(lr(penalty="elasticnet", solver="saga")),
                              {"m__C": np.logspace(-2, 1, 4), "m__l1_ratio": [0.2, 0.5, 0.8]}),
        "tuned_kbest_logistic": (_kbest(lr(), f_classif),
                                 {"sel__k": _k_grid(n_features), "m__C": np.logspace(-2, 1, 4)}),
        "tuned_boosting": (HistGradientBoostingClassifier(max_iter=200, class_weight="balanced", random_state=0),
                           {"learning_rate": [0.03, 0.1], "max_leaf_nodes": [8, 31], "l2_regularization": [0.0, 1.0]}),
        "tuned_random_forest": (Pipeline([("imp", SimpleImputer(strategy="median")),
                                          ("m", RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                                                       n_jobs=-1, random_state=0))]),
                                {"m__min_samples_leaf": [5, 20]}),
    }


# --------------------------------------------------------------------------
# Published-algorithm reimplementations (P2)
# --------------------------------------------------------------------------
class PerGroupClassifier(BaseEstimator, ClassifierMixin):
    """Lu-style: separate model per platform; falls back to a pooled model when a group is small."""

    def __init__(self, base=None, group_col="platform", min_rows=40):
        self.base, self.group_col, self.min_rows = base, group_col, min_rows

    def fit(self, X, y):
        X = X.copy(); g = X.pop(self.group_col).fillna("unknown").to_numpy()
        self.classes_ = np.unique(y)
        self.pooled_ = clone(self.base).fit(X, y)
        self.models_ = {}
        for v in np.unique(g):
            m = g == v
            if m.sum() >= self.min_rows and len(np.unique(y[m])) == 2:
                self.models_[v] = clone(self.base).fit(X[m], y[m])
        return self

    def decision_function(self, X):
        X = X.copy(); g = X.pop(self.group_col).fillna("unknown").to_numpy()
        out = self.pooled_.decision_function(X)
        for v, mdl in self.models_.items():
            m = g == v
            if m.any():
                out[m] = mdl.decision_function(X[m])
        return out

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)


class PerSensorStack(BaseEstimator, ClassifierMixin):
    """Chikersal-style (simplified): one gradient-boosting model per sensor family, stacked by
    logistic regression on out-of-fold probabilities (folds grouped by person)."""

    def __init__(self, families=tuple(FAMILIES), groups=None, learning_rate=0.1):
        self.families, self.groups, self.learning_rate = families, groups, learning_rate

    def _cols(self, X):
        return {f: [c for c in X.columns if c.startswith(f)] for f in self.families
                if any(c.startswith(f) for c in X.columns)}

    def fit(self, X, y, groups=None):
        groups = groups if groups is not None else self.groups
        self.cols_ = self._cols(X)
        self.classes_ = np.unique(y)
        oof = np.zeros((len(X), len(self.cols_)))
        gkf = GroupKFold(n_splits=3)
        base = HistGradientBoostingClassifier(max_iter=150, learning_rate=self.learning_rate,
                                              class_weight="balanced", random_state=0)
        for j, (f, cols) in enumerate(self.cols_.items()):
            for tr, te in gkf.split(X, y, groups):
                oof[te, j] = clone(base).fit(X.iloc[tr][cols], y[tr]).predict_proba(X.iloc[te][cols])[:, 1]
        self.base_models_ = {f: clone(base).fit(X[cols], y) for f, cols in self.cols_.items()}
        self.meta_ = LogisticRegression(class_weight="balanced", max_iter=2000).fit(oof, y)
        return self

    def _meta_X(self, X):
        return np.column_stack([m.predict_proba(X[self.cols_[f]])[:, 1] for f, m in self.base_models_.items()])

    def decision_function(self, X):
        return self.meta_.decision_function(self._meta_X(X))

    def predict(self, X):
        return self.meta_.predict(self._meta_X(X))


def published(columns: list[str]) -> dict:
    """Return {name: (estimator, grid, feature_columns)} for the GLOBEM reimplementations."""
    def fam(*f, seg=":14dhist"):
        return [c for c in columns if c.split("__")[0] in f and c.endswith(seg.replace(":", "__"))]

    svm = lambda: _lin(SVC(kernel="rbf", class_weight="balanced"))  # noqa: E731
    svm_grid = {"m__C": [0.1, 1, 10], "m__gamma": ["scale", 0.01]}
    lr = lambda **kw: LogisticRegression(class_weight="balanced", max_iter=3000, **kw)  # noqa: E731
    epochs = [c for c in columns
              if c.split("__")[0] in ("f_loc", "f_screen", "f_steps", "f_slp")
              and c.split("__")[-1] in ("morning", "afternoon", "evening", "night")]
    out = {
        "Canzian-style": (svm(), svm_grid, fam("f_loc")),
        "Saeb-style": (_lin(lr(penalty="elasticnet", solver="saga")),
                       {"m__C": np.logspace(-2, 1, 4), "m__l1_ratio": [0.2, 0.5, 0.8]}, fam("f_loc", "f_screen")),
        "Farhan-style": (svm(), svm_grid, fam("f_loc", "f_steps")),
        "Wahle-style": (Pipeline([("imp", SimpleImputer(strategy="median")),
                                  ("m", RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                                               n_jobs=-1, random_state=0))]),
                        {"m__min_samples_leaf": [5, 20]}, fam("f_steps", "f_loc", "f_screen", "f_call")),
        "Wang-style": (_lin(lr(penalty="l1", solver="liblinear")), {"m__C": np.logspace(-2, 1, 4)},
                       fam("f_loc", "f_screen", "f_steps", "f_slp")),
        "Lu-style": (PerGroupClassifier(base=_lin(lr())), {"base__m__C": np.logspace(-2, 1, 4)},
                     fam("f_loc", "f_steps", "f_slp") + ["platform"]),
        "Chikersal-style": (PerSensorStack(), {"learning_rate": [0.05, 0.1]}, fam(*FAMILIES)),
        "Xu-I-style": (Pipeline([("imp", SimpleImputer(strategy="median")), ("sel", SelectKBest(f_classif)),
                                 ("m", AdaBoostClassifier(random_state=0))]),
                       {"sel__k": [25, 50], "m__n_estimators": [50, 200]}, epochs),
    }
    return {k: v for k, v in out.items() if len([c for c in v[2] if c != "platform"]) > 0}


# --------------------------------------------------------------------------
# Fitting helper
# --------------------------------------------------------------------------
def fit_tuned(est, grid, X, y, groups, scoring, seed=0):
    """Inner grouped 3-fold grid search; returns the refit best estimator."""
    n_groups = len(np.unique(groups))
    cv = GroupKFold(n_splits=min(3, n_groups))
    if isinstance(est, PerSensorStack):
        best, best_score = None, -np.inf
        from sklearn.metrics import roc_auc_score
        for lrate in grid["learning_rate"]:
            scores = []
            for tr, te in cv.split(X, y, groups):
                m = PerSensorStack(learning_rate=lrate).fit(X.iloc[tr], y[tr], groups[tr])
                if len(np.unique(y[te])) == 2:
                    scores.append(roc_auc_score(y[te], m.decision_function(X.iloc[te])))
            s = np.mean(scores) if scores else -np.inf
            if s > best_score:
                best, best_score = lrate, s
        return PerSensorStack(learning_rate=best).fit(X, y, groups)
    gs = GridSearchCV(est, grid, cv=cv, scoring=scoring, n_jobs=1, error_score=np.nan, refit=True)
    gs.fit(X, y, groups=groups)
    return gs.best_estimator_


def score_of(model, X):
    if hasattr(model, "decision_function"):
        try:
            return model.decision_function(X)
        except Exception:  # noqa: BLE001
            pass
    return model.predict_proba(X)[:, 1]
