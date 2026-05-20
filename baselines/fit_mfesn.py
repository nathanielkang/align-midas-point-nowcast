"""Lightweight reservoir forecaster (MFESN-style point benchmark)."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from sklearn.linear_model import Ridge


class MFESN:
    """Random reservoir + ridge readout on flattened HF input."""

    def __init__(
        self,
        n_reservoir: int = 120,
        spectral_radius: float = 0.9,
        leak: float = 0.3,
        seed: int = 42,
    ) -> None:
        self.n_reservoir = n_reservoir
        self.spectral_radius = spectral_radius
        self.leak = leak
        self.rng = np.random.default_rng(seed)
        self.readout = Ridge(alpha=1.0)
        self.W_in: np.ndarray | None = None
        self.W: np.ndarray | None = None
        self.state: np.ndarray | None = None

    def _init_weights(self, n_in: int) -> None:
        self.W_in = self.rng.uniform(-0.5, 0.5, (self.n_reservoir, n_in))
        W = self.rng.uniform(-1, 1, (self.n_reservoir, self.n_reservoir))
        radius = np.max(np.abs(np.linalg.eigvals(W)))
        self.W = W * (self.spectral_radius / (radius + 1e-12))

    def _reservoir_states(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        if self.W_in is None:
            self._init_weights(X.shape[1])
        assert self.W is not None and self.W_in is not None
        H = np.zeros((n, self.n_reservoir))
        h = np.zeros(self.n_reservoir)
        for t in range(n):
            u = self.W_in @ X[t]
            h = (1 - self.leak) * h + self.leak * np.tanh(self.W @ h + u)
            H[t] = h
        return H

    def fit(self, y_train: ArrayLike, X_train: ArrayLike) -> MFESN:
        y = np.asarray(y_train, dtype=np.float64)
        X = np.asarray(X_train, dtype=np.float64)
        H = self._reservoir_states(X)
        self.readout.fit(H, y)
        return self

    def predict(self, X_new: ArrayLike) -> np.ndarray:
        X = np.asarray(X_new, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        H = self._reservoir_states(X)
        return self.readout.predict(H)
