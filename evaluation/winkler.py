from __future__ import annotations

import numpy as np


def compute_winkler_scores_individual(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float = 0.1,
) -> np.ndarray:
    """Per-observation Winkler (1972) interval scores.

    Score penalizes width plus a 2/alpha penalty for observations outside the interval.
    """
    y_true, lower, upper = np.asarray(y_true, float), np.asarray(lower, float), np.asarray(upper, float)
    width = upper - lower

    below = y_true < lower
    above = y_true > upper

    penalty = np.zeros_like(y_true, dtype=float)
    penalty[below] = (2.0 / alpha) * (lower[below] - y_true[below])
    penalty[above] = (2.0 / alpha) * (y_true[above] - upper[above])

    return width + penalty


def compute_winkler_score(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float = 0.1,
) -> float:
    """Mean Winkler (1972) interval score across all observations."""
    scores = compute_winkler_scores_individual(y_true, lower, upper, alpha)
    return float(scores.mean())
