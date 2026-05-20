"""Online conformal prediction with signed residuals (Angelopoulos et al., 2024)."""

from __future__ import annotations


class OnlineConformal:
    """Adaptive quantile tracking for asymmetric prediction intervals.

    Maintains two-sided signed-residual thresholds (q_lower, q_upper) updated
    via online gradient descent on pinball loss, following the two-clock
    protocol: intervals issued at t_tau using state S_{t_tau^-}, state updated
    when Y_tau is released at d_tau.

    Parameters
    ----------
    alpha : float
        Target miscoverage level (e.g. 0.1 for 90% intervals).
    eta : float
        Learning rate for quantile updates.
    """

    def __init__(self, alpha: float = 0.1, eta: float = 0.01) -> None:
        self.alpha = alpha
        self.eta = eta
        # Wide initial band until enough residuals are observed
        self.q_lower: float = -1.0
        self.q_upper: float = 1.0

    def get_interval(self, y_hat: float) -> tuple[float, float]:
        """Construct prediction interval using current state S_{t_tau^-}.

        Parameters
        ----------
        y_hat : float
            Point forecast from base MIDAS model.

        Returns
        -------
        tuple[float, float]
            (lower_bound, upper_bound) of the prediction interval.
        """
        return (y_hat + self.q_lower, y_hat + self.q_upper)

    def update(self, e: float) -> None:
        """Update quantile thresholds after observing true target.

        Called at d_tau when Y_tau becomes available.
        e = Y_tau - y_hat_tau (signed residual).

        Update rule (online quantile tracking):
            q_lower += eta * (alpha/2 - I(e < q_lower))
            q_upper += eta * (alpha/2 - I(e > q_upper))
        """
        tau_lo = self.alpha / 2.0
        tau_hi = 1.0 - self.alpha / 2.0
        self.q_lower += self.eta * (tau_lo - float(e < self.q_lower))
        self.q_upper += self.eta * (tau_hi - float(e < self.q_upper))
        if self.q_lower > self.q_upper:
            mid = 0.5 * (self.q_lower + self.q_upper)
            self.q_lower, self.q_upper = mid - 1e-6, mid + 1e-6

    def get_state(self) -> dict:
        """Serialize current state for logging or checkpointing."""
        return {
            "q_lower": self.q_lower,
            "q_upper": self.q_upper,
            "alpha": self.alpha,
            "eta": self.eta,
        }

    def set_state(self, state: dict) -> None:
        """Restore state from a previously saved checkpoint."""
        self.q_lower = state["q_lower"]
        self.q_upper = state["q_upper"]
        if "alpha" in state:
            self.alpha = state["alpha"]
        if "eta" in state:
            self.eta = state["eta"]
