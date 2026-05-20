"""ACI-style adaptive miscoverage level for signed-residual online conformal."""

from __future__ import annotations

import numpy as np


class AdaptiveSignedConformal:
    """Online signed quantiles with adaptive target miscoverage (Gibbs--Candès style).

    When coverage is too low, ``alpha_t`` increases so subsequent intervals widen.
  """

    def __init__(
        self,
        alpha: float = 0.1,
        eta: float = 0.02,
        gamma: float = 0.05,
    ) -> None:
        self.alpha_target = alpha
        self.alpha_t = alpha
        self.eta = eta
        self.gamma = gamma
        self.q_lower = -1.5
        self.q_upper = 1.5

    @property
    def alpha(self) -> float:
        """Effective miscoverage for pool-based split steps."""
        return self.alpha_t

    def get_interval(self, y_hat: float) -> tuple[float, float]:
        return y_hat + self.q_lower, y_hat + self.q_upper

    def update(self, y_true: float, y_hat: float) -> None:
        lo, hi = self.get_interval(y_hat)
        missed = not (lo <= y_true <= hi)
        self.alpha_t = float(
            np.clip(
                self.alpha_t + self.gamma * (self.alpha_target - float(missed)),
                1e-3,
                0.45,
            )
        )
        e = y_true - y_hat
        tau_lo = self.alpha_t / 2.0
        tau_hi = 1.0 - self.alpha_t / 2.0
        self.q_lower += self.eta * (tau_lo - float(e < self.q_lower))
        self.q_upper += self.eta * (tau_hi - float(e < self.q_upper))
        if self.q_lower > self.q_upper:
            mid = 0.5 * (self.q_lower + self.q_upper)
            self.q_lower, self.q_upper = mid - 1e-6, mid + 1e-6
