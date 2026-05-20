"""Almon-lag MIDAS (Ghysels-style pioneer) on flattened daily HF blocks."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize


def _almon_features(x_lags: np.ndarray, theta: np.ndarray) -> float:
    """Scalar Almon aggregate of K daily lags (x_lags length K)."""
    k = np.arange(1, len(x_lags) + 1, dtype=np.float64)
    w = np.exp(theta[0] * k + theta[1] * (k / len(x_lags)))
    w /= w.sum() + 1e-12
    return float(np.dot(w, x_lags))


class AlmonMIDAS:
    """MIDAS with one Almon polynomial per HF series (5 aggregates -> OLS)."""

    def __init__(self, K: int = 22, n_hf_series: int = 5) -> None:
        self.K = K
        self.n_hf_series = n_hf_series
        self.theta_: np.ndarray | None = None
        self.beta_: np.ndarray | None = None
        self.intercept_: float = 0.0

    def _design(self, X: np.ndarray, theta: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        p = self.n_hf_series
        Z = np.zeros((n, p))
        for i in range(n):
            for j in range(p):
                block = X[i, j * self.K : (j + 1) * self.K]
                Z[i, j] = _almon_features(block, theta)
        return Z

    def fit(self, y_train: ArrayLike, X_train: ArrayLike) -> AlmonMIDAS:
        y = np.asarray(y_train, dtype=np.float64)
        X = np.asarray(X_train, dtype=np.float64)

        def loss_theta(th: np.ndarray) -> float:
            Z = self._design(X, th)
            Z1 = np.column_stack([np.ones(len(y)), Z])
            coef, _, _, _ = np.linalg.lstsq(Z1, y, rcond=None)
            resid = y - Z1 @ coef
            return float(np.mean(resid**2))

        res = minimize(
            loss_theta,
            x0=np.array([0.0, -0.5]),
            method="L-BFGS-B",
        )
        self.theta_ = res.x
        Z = self._design(X, self.theta_)
        Z1 = np.column_stack([np.ones(len(y)), Z])
        coef, _, _, _ = np.linalg.lstsq(Z1, y, rcond=None)
        self.intercept_ = float(coef[0])
        self.beta_ = coef[1:]
        return self

    def predict(self, X_new: ArrayLike) -> np.ndarray:
        if self.theta_ is None or self.beta_ is None:
            raise RuntimeError("Model not fitted.")
        X = np.asarray(X_new, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        Z = self._design(X, self.theta_)
        return Z @ self.beta_ + self.intercept_
