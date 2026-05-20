"""Symmetric ACI on OACS-filtered absolute residuals (vintage-correct scores)."""

from __future__ import annotations

import numpy as np


class OACSSymmetricACI:
    """Adaptive quantile of |e| using only OACS-pool scores at issue time."""

    def __init__(self, alpha: float = 0.1, gamma: float = 0.05) -> None:
        self.alpha_target = alpha
        self.alpha_t = alpha
        self.gamma = gamma
        self._fallback_q = 1.5

    def interval_from_pool(
        self, y_hat: float, pool_scores: list[float]
    ) -> tuple[float, float]:
        if not pool_scores:
            q = self._fallback_q
            return y_hat - q, y_hat + q
        abs_s = [abs(float(s)) for s in pool_scores]
        n = len(abs_s)
        level = min(1.0, (1.0 - self.alpha_t) * (1.0 + 1.0 / n))
        q = float(np.quantile(abs_s, level))
        return y_hat - q, y_hat + q

    def update(self, y_true: float, y_hat: float) -> None:
        lo, hi = self.interval_from_pool(y_hat, [])
        # use last issued interval width proxy via fallback if empty pool at update
        missed = not (lo <= y_true <= hi)
        self.alpha_t = float(
            np.clip(
                self.alpha_t + self.gamma * (self.alpha_target - float(missed)),
                1e-3,
                0.45,
            )
        )
