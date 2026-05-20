"""Split conformal inference with signed residuals."""

from __future__ import annotations

import numpy as np


def compute_empirical_quantile(scores: list[float] | np.ndarray, level: float) -> float:
    """Compute empirical quantile at the given level.

    Uses numpy's linear interpolation (type 7) which corresponds to the
    standard conformal prediction quantile.

    Parameters
    ----------
    scores : array-like
        Signed residuals from calibration pool.
    level : float
        Quantile level in (0, 1).

    Returns
    -------
    float
        Empirical quantile value.
    """
    return float(np.quantile(scores, level))


def build_signed_interval(
    y_hat: float,
    scores: list[float] | np.ndarray,
    alpha: float = 0.1,
    inflate_coef: float = 1.0,
) -> tuple[float, float]:
    """Construct prediction interval from signed calibration residuals.

    Given e_k = Y_k - y_hat_k for k in OACS pool, the interval is:
        [y_hat + Q(alpha/2), y_hat + Q(1 - alpha/2)]

    where Q(p) is the empirical p-quantile of the signed scores.

    Parameters
    ----------
    y_hat : float
        Point forecast for the target origin.
    scores : array-like
        Signed residuals from the OACS-filtered calibration pool.
    alpha : float
        Target miscoverage level.

    Returns
    -------
    tuple[float, float]
        (lower_bound, upper_bound) of the prediction interval.

    Raises
    ------
    ValueError
        If scores is empty (no calibration data available).
    """
    if len(scores) == 0:
        raise ValueError("Cannot build interval from empty calibration pool.")

    arr = np.asarray(scores, dtype=np.float64)
    n = len(arr)
    # Finite-sample conformal inflation (same spirit as ACI / split conformal).
    inflate = 1.0 + float(inflate_coef) / max(n, 1)
    q_lower = compute_empirical_quantile(arr, min(1.0, (alpha / 2.0) * inflate))
    q_upper = compute_empirical_quantile(arr, min(1.0, (1.0 - alpha / 2.0) * inflate))
    return (y_hat + q_lower, y_hat + q_upper)
