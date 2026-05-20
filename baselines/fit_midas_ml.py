"""Sparse penalized regression on mixed-frequency features (MIDAS-ML style).

Lightweight Python analogue of Babii et al. (2022): high-dimensional HF lags
with elastic-net shrinkage on the same flattened design matrix as U-MIDAS.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler


class MIDASML:
    """Elastic-net point forecaster on stacked daily HF lags."""

    def __init__(
        self,
        alpha: float = 0.05,
        l1_ratio: float = 0.5,
        max_iter: int = 8000,
    ) -> None:
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.scaler = StandardScaler()
        self.model = ElasticNet(
            alpha=alpha,
            l1_ratio=l1_ratio,
            max_iter=max_iter,
            fit_intercept=True,
        )

    def fit(self, y_train: ArrayLike, X_train: ArrayLike) -> MIDASML:
        y = np.asarray(y_train, dtype=np.float64)
        X = np.asarray(X_train, dtype=np.float64)
        if len(y) < 8:
            raise ValueError("Need at least 8 training points for MIDAS-ML")
        Xs = self.scaler.fit_transform(X)
        self.model.fit(Xs, y)
        return self

    def predict(self, X_new: ArrayLike) -> np.ndarray:
        X = np.asarray(X_new, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return self.model.predict(self.scaler.transform(X))
