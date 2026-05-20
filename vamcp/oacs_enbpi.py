"""Multi-lookback symmetric conformal on OACS-filtered absolute residuals."""

from __future__ import annotations

import numpy as np


class OACSMultiWindow:
    """EnbPI-style max quantile over lookbacks, restricted to OACS pool scores."""

    def __init__(
        self,
        alpha: float = 0.1,
        lookbacks: tuple[int, ...] = (6, 12, 24, 36, 48, 60),
    ) -> None:
        self.alpha = alpha
        self.lookbacks = lookbacks

    def interval_from_ordered_abs(
        self, y_hat: float, abs_scores: list[float]
    ) -> tuple[float, float]:
        if len(abs_scores) < 3:
            q = 1.5
            return y_hat - q, y_hat + q
        qs: list[float] = []
        arr = np.asarray(abs_scores, dtype=np.float64)
        for lb in self.lookbacks:
            window = arr[-lb:] if len(arr) >= lb else arr
            if len(window) < 3:
                continue
            n = len(window)
            level = min(1.0, (1.0 - self.alpha) * (1.0 + 1.0 / n))
            qs.append(float(np.quantile(window, level)))
        q = max(qs) if qs else 1.5
        return y_hat - q, y_hat + q
