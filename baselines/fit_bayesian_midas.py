"""Bayesian linear MIDAS with Gaussian predictive intervals (density proxy)."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import StandardScaler


class BayesianMIDAS:
    """Bayesian ridge on HF lags; intervals from predictive variance."""

    def __init__(self, z_score: float = 1.645) -> None:
        self.z = z_score
        self.scaler = StandardScaler()
        self.model = BayesianRidge()

    def fit(self, y_train: ArrayLike, X_train: ArrayLike) -> BayesianMIDAS:
        y = np.asarray(y_train, dtype=np.float64)
        X = self.scaler.fit_transform(np.asarray(X_train, dtype=np.float64))
        self.model.fit(X, y)
        return self

    def predict(self, X_new: ArrayLike) -> np.ndarray:
        X = self.scaler.transform(np.asarray(X_new, dtype=np.float64))
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return self.model.predict(X)

    def predict_interval(self, X_new: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X = self.scaler.transform(np.asarray(X_new, dtype=np.float64))
        if X.ndim == 1:
            X = X.reshape(1, -1)
        y_hat, y_std = self.model.predict(X, return_std=True)
        lo = y_hat - self.z * y_std
        hi = y_hat + self.z * y_std
        return y_hat, lo, hi
