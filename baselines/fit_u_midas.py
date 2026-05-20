from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


class UMIDAS:
    """Unrestricted MIDAS (B2): OLS with individual lag coefficients.

    Expanding window from 1990 is handled externally by the calling code.
    X_train shape: (n_months, K * n_hf_series).
    """

    def __init__(self, K: int = 22, n_hf_series: int = 5) -> None:
        self.K = K
        self.n_hf_series = n_hf_series
        self.coef_: np.ndarray | None = None
        self.intercept_: float | None = None

    def fit(self, y_train: ArrayLike, X_train: ArrayLike) -> UMIDAS:
        y = np.asarray(y_train, dtype=np.float64)
        X = np.asarray(X_train, dtype=np.float64)

        X_aug = np.column_stack([np.ones(X.shape[0]), X])
        params, _, _, _ = np.linalg.lstsq(X_aug, y, rcond=None)

        self.intercept_ = params[0]
        self.coef_ = params[1:]
        return self

    def predict(self, X_new: ArrayLike) -> np.ndarray:
        X = np.asarray(X_new, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return X @ self.coef_ + self.intercept_
