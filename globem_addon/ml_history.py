"""History-only baseline for GLOBEM (added by the dp-audit validity study).

The classifier ignores all sensing features. In GLOBEM's single-dataset within-user protocol
it learns, from each person's training weeks only, that person's depression rate (config
ml_history_rate) or last training label (config ml_history_last), and predicts that for the
person's test weeks. People unseen in training get the overall training rate.

Rows are prepared with DepressionDetectionAlgorithm_ML_basic.prep_data_repo, so row filtering
follows GLOBEM's own rules for the feature list in the config.
"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__))))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
from algorithm.base import DepressionDetectionClassifierBase
from algorithm.ml_basic import DepressionDetectionAlgorithm_ML_basic
from data_loader.data_loader_ml import DataRepo


class DepressionDetectionClassifier_ML_history(DepressionDetectionClassifierBase):
    def __init__(self, mode: str = "rate"):
        self.mode = mode

    @staticmethod
    def _pids(X):
        if isinstance(X, pd.DataFrame):
            return X["pid"].astype(str).to_numpy()
        return np.asarray(X)[:, 0].astype(str)

    def fit(self, X, y):
        pids, y = self._pids(X), np.asarray(y).astype(float)
        df = pd.DataFrame({"pid": pids, "y": y})
        self.global_rate_ = float(df["y"].mean())
        if self.mode == "last":
            self.score_ = df.groupby("pid")["y"].last().to_dict()
        else:
            self.score_ = df.groupby("pid")["y"].mean().to_dict()
        self.classes_ = np.array([False, True])
        return self

    def _score(self, X):
        return np.array([self.score_.get(p, self.global_rate_) for p in self._pids(X)], dtype=float)

    def predict(self, X, y=None):
        return self._score(X) >= 0.5

    def predict_proba(self, X, y=None):
        s = self._score(X)
        return np.column_stack([1 - s, s])


class DepressionDetectionAlgorithm_ML_history(DepressionDetectionAlgorithm_ML_basic):
    def __init__(self, config_dict=None, config_name="ml_history_rate"):
        super().__init__(config_dict, config_name)
        self.mode = "last" if "last" in config_name else "rate"

    def prep_data_repo(self, dataset, flag_train: bool = True) -> DataRepo:
        repo = super().prep_data_repo(dataset, flag_train)
        X = pd.DataFrame({"pid": np.asarray(repo.pids).astype(str)}, index=repo.X.index)
        self.data_repo = DataRepo(X=X, y=repo.y, pids=repo.pids)
        return self.data_repo

    def prep_model(self, data_train=None, criteria: str = "balanced_acc"):
        return DepressionDetectionClassifier_ML_history(mode=self.mode)
