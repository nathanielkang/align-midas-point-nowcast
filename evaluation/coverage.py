from __future__ import annotations

import numpy as np


def compute_coverage(
    y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> float:
    """Empirical coverage (pi-hat): fraction of observations inside the interval."""
    y_true, lower, upper = np.asarray(y_true), np.asarray(lower), np.asarray(upper)
    hits = (lower <= y_true) & (y_true <= upper)
    return float(hits.mean())


def compute_miscoverage_error(coverage: float, alpha: float = 0.1) -> float:
    """Absolute deviation of empirical coverage from nominal (1 - alpha)."""
    return abs(coverage - (1.0 - alpha))


def compute_mean_width(lower: np.ndarray, upper: np.ndarray) -> float:
    """Mean interval width."""
    lower, upper = np.asarray(lower), np.asarray(upper)
    return float((upper - lower).mean())


def compute_rolling_coverage(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    window: int = 12,
) -> np.ndarray:
    """Rolling empirical coverage with specified window size."""
    y_true, lower, upper = np.asarray(y_true), np.asarray(lower), np.asarray(upper)
    hits = ((lower <= y_true) & (y_true <= upper)).astype(float)
    kernel = np.ones(window) / window
    rolling = np.convolve(hits, kernel, mode="valid")
    return rolling
