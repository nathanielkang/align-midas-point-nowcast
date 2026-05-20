"""Adaptive Conformal Inference (ACI) for symmetric intervals around a point forecast.

Reference: Gibbs & Candès (2021), NeurIPS — adaptive miscoverage level with
absolute residual scores. Used as a distribution-free interval baseline on the
same quantile MIDAS median track as VaMCP.
"""

from __future__ import annotations

import numpy as np


class AdaptiveConformalInference:
    """Symmetric ACI intervals: C_t = [y_hat - q_t, y_hat + q_t]."""

    def __init__(
        self,
        alpha: float = 0.1,
        gamma: float = 0.05,
        initial_q: float = 1.0,
    ) -> None:
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if gamma <= 0:
            raise ValueError("gamma must be positive")
        self.alpha_target = alpha
        self.gamma = gamma
        self.alpha_t = alpha
        self.scores: list[float] = []
        self._q = initial_q

    def get_interval(self, y_hat: float) -> tuple[float, float]:
        q = self._current_quantile()
        return y_hat - q, y_hat + q

    def _current_quantile(self) -> float:
        n = len(self.scores)
        if n == 0:
            return self._q
        level = min(1.0, (1.0 - self.alpha_t) * (1.0 + 1.0 / n))
        return float(np.quantile(self.scores, level))

    def update(self, y_true: float, y_hat: float) -> None:
        lower, upper = self.get_interval(y_hat)
        missed = not (lower <= y_true <= upper)
        self.alpha_t = self.alpha_t + self.gamma * (
            self.alpha_target - (1.0 if missed else 0.0)
        )
        self.alpha_t = float(np.clip(self.alpha_t, 1e-4, 1.0 - 1e-4))
        self.scores.append(abs(y_true - y_hat))
        self._q = self._current_quantile()
