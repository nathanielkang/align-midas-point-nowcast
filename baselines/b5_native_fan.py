from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from .fit_b5 import QuantileMIDAS


class B5NativeFan:
    """Native fan chart from Quantile MIDAS (B5).

    Provides [q_lower, q_upper] prediction intervals as the competitor
    interval method against VaMCP conformal intervals.
    """

    def __init__(
        self,
        quantile_midas: QuantileMIDAS,
        lower_q: float = 0.1,
        upper_q: float = 0.9,
    ) -> None:
        self.quantile_midas = quantile_midas
        self.lower_q = lower_q
        self.upper_q = upper_q

    def get_interval(self, X_new: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        return self.quantile_midas.get_native_fan(
            X_new, lower_q=self.lower_q, upper_q=self.upper_q
        )

    def get_coverage(self, y_true: ArrayLike, X: ArrayLike) -> float:
        y = np.asarray(y_true, dtype=np.float64)
        lower, upper = self.get_interval(X)
        covered = (y >= lower) & (y <= upper)
        return float(np.mean(covered))
