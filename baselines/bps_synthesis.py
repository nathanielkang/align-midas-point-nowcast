"""Simplified Bayesian predictive synthesis (McAlinn-style density combine)."""

from __future__ import annotations

import numpy as np


class PredictiveSynthesis:
    """Inverse-MSE weighted point combine + Gaussian spread from component errors."""

    def __init__(self, z: float = 1.645, lookback: int = 24) -> None:
        self.z = z
        self.lookback = lookback
        self.sq_err: dict[str, list[float]] = {}

    def _weights(self, names: list[str]) -> np.ndarray:
        inv = []
        for nm in names:
            errs = self.sq_err.get(nm, [])
            if len(errs) < 6:
                inv.append(1.0)
            else:
                mse = float(np.mean(errs[-self.lookback :]))
                inv.append(1.0 / (mse + 1e-6))
        inv = np.asarray(inv)
        return inv / inv.sum()

    def combine_interval(
        self, preds: dict[str, float]
    ) -> tuple[float, float, float]:
        names = sorted(preds.keys())
        w = self._weights(names)
        y_hat = float(sum(w[i] * preds[names[i]] for i in range(len(names))))
        spread = 0.0
        for i, nm in enumerate(names):
            errs = self.sq_err.get(nm, [])
            if len(errs) >= 3:
                spread += w[i] * float(np.sqrt(np.mean(errs[-self.lookback :])))
            else:
                spread += w[i] * 0.5
        spread = max(spread, 0.05)
        return y_hat, y_hat - self.z * spread, y_hat + self.z * spread

    def update(self, preds: dict[str, float], y_true: float) -> None:
        for nm, p in preds.items():
            self.sq_err.setdefault(nm, []).append((y_true - p) ** 2)
