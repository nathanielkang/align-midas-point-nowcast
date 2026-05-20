from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


class NaiveB9:
    """Naive baseline (B9): historical average forecast."""

    def __init__(self) -> None:
        self.mean_: float | None = None

    def fit(self, y_train: ArrayLike) -> NaiveB9:
        y = np.asarray(y_train, dtype=np.float64)
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, n: int = 1) -> np.ndarray:
        if self.mean_ is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        return np.full(n, self.mean_)
