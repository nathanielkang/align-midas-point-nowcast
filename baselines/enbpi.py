"""EnbPI-style ensemble conformal intervals (simplified Xu et al. 2023)."""

from __future__ import annotations

import numpy as np


class EnbPI:
    """Ensemble of residual pools over multiple lookback windows."""

    def __init__(
        self,
        alpha: float = 0.1,
        lookbacks: tuple[int, ...] = (12, 24, 36, 48, 60),
    ) -> None:
        self.alpha = alpha
        self.lookbacks = lookbacks
        self.abs_residuals: list[float] = []

    def get_interval(self, y_hat: float) -> tuple[float, float]:
        if len(self.abs_residuals) < 5:
            q = 1.0
        else:
            qs = []
            for lb in self.lookbacks:
                window = self.abs_residuals[-lb:] if len(self.abs_residuals) >= lb else self.abs_residuals
                n = len(window)
                level = min(1.0, (1.0 - self.alpha) * (1.0 + 1.0 / max(n, 1)))
                qs.append(float(np.quantile(window, level)))
            q = max(qs)
        return y_hat - q, y_hat + q

    def update(self, y_true: float, y_hat: float) -> None:
        self.abs_residuals.append(abs(y_true - y_hat))
