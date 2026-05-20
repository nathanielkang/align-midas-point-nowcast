"""Release-aligned MIDAS point forecaster (mask by R_set, no zero-fill for excluded series)."""

from __future__ import annotations

from typing import FrozenSet

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.preprocessing import StandardScaler

from baselines.fit_almon_midas import AlmonMIDAS
from baselines.fit_mfesn import MFESN
from baselines.naive_b9 import NaiveB9

HF_BLOCK = 22


def build_aligned_matrix(
    hf_data: dict[str, pd.Series],
    origin_date,
    R_set: FrozenSet[str],
    hf_order: list[str],
    K: int = HF_BLOCK,
    *,
    full_width: bool = True,
) -> np.ndarray:
    """Build HF design row. If full_width, return length len(hf_order)*K with zeros for j not in R_set."""
    row: list[float] = []
    for sid in hf_order:
        if not full_width and sid not in R_set:
            continue
        if sid not in R_set:
            row.extend([0.0] * K)
            continue
        series = hf_data[sid]
        avail = series[series.index <= origin_date]
        if len(avail) < K:
            vals = np.zeros(K)
            vals[: len(avail)] = avail.values[-len(avail) :]
        else:
            vals = avail.values[-K:]
        row.extend(vals.tolist())
    return np.array(row, dtype=np.float64)


def apply_rset_row_mask(
    X: np.ndarray,
    R_set: FrozenSet[str],
    hf_order: list[str],
    K: int = HF_BLOCK,
) -> np.ndarray:
    """Zero entire lag blocks for series not in R_set (structural exclusion, not imputation)."""
    X = np.asarray(X, dtype=np.float64).copy()
    if X.ndim == 1:
        X = X.reshape(1, -1)
    for j, sid in enumerate(hf_order):
        if sid not in R_set:
            X[:, j * K : (j + 1) * K] = 0.0
    return X


class AlignMIDAS:
    """Elastic-net / ridge on R_set-masked stacked lags (Babii-style sparse MIDAS)."""

    def __init__(
        self,
        alpha: float = 0.01,
        l1_ratio: float = 0.3,
        model: str = "elasticnet",
    ) -> None:
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.model = model
        self.scaler = StandardScaler()
        if model == "ridge":
            self._est = Ridge(alpha=alpha, fit_intercept=True)
        else:
            self._est = ElasticNet(
                alpha=alpha,
                l1_ratio=l1_ratio,
                max_iter=12000,
                fit_intercept=True,
            )

    def fit(
        self,
        y_train: ArrayLike,
        X_train: ArrayLike,
        R_masks: list[FrozenSet[str]] | None = None,
        hf_order: list[str] | None = None,
    ) -> AlignMIDAS:
        y = np.asarray(y_train, dtype=np.float64)
        X = np.asarray(X_train, dtype=np.float64)
        if R_masks is not None and hf_order is not None:
            rows = []
            for i, R in enumerate(R_masks):
                rows.append(apply_rset_row_mask(X[i : i + 1], R, hf_order)[0])
            X = np.array(rows)
        Xs = self.scaler.fit_transform(X)
        self._est.fit(Xs, y)
        return self

    def predict(
        self,
        X_new: ArrayLike,
        R_set: FrozenSet[str] | None = None,
        hf_order: list[str] | None = None,
    ) -> np.ndarray:
        X = np.asarray(X_new, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if R_set is not None and hf_order is not None:
            X = apply_rset_row_mask(X, R_set, hf_order)
        return self._est.predict(self.scaler.transform(X))


class BlendAlignMIDAS:
    """Convex blend of naive and release-aligned Almon MIDAS (tuned on pre-crisis window)."""

    def __init__(self, blend_w: float = 0.5) -> None:
        self.blend_w = float(blend_w)
        self._naive = NaiveB9()
        self._almon = AlignAlmonMIDAS(K=HF_BLOCK, n_hf_series=5)

    def fit(
        self,
        y_train: ArrayLike,
        X_train: ArrayLike,
        R_masks: list[FrozenSet[str]] | None = None,
        hf_order: list[str] | None = None,
    ) -> BlendAlignMIDAS:
        self._naive.fit(y_train)
        self._almon.fit(y_train, X_train, R_masks, hf_order)
        return self

    def predict(
        self,
        X_new: ArrayLike,
        R_set: FrozenSet[str] | None = None,
        hf_order: list[str] | None = None,
    ) -> np.ndarray:
        p0 = self._naive.predict(1)[0]
        p1 = self._almon.predict(X_new, R_set, hf_order)[0]
        w = self.blend_w
        return np.array([w * p0 + (1.0 - w) * p1])


class AlignAlmonMIDAS:
    """Almon MIDAS on R_set-masked full-width design (inactive blocks structurally zero)."""

    def __init__(self, K: int = HF_BLOCK, n_hf_series: int = 5) -> None:
        self.inner = AlmonMIDAS(K=K, n_hf_series=n_hf_series)

    def fit(
        self,
        y_train: ArrayLike,
        X_train: ArrayLike,
        R_masks: list[FrozenSet[str]] | None = None,
        hf_order: list[str] | None = None,
    ) -> AlignAlmonMIDAS:
        X = np.asarray(X_train, dtype=np.float64)
        if R_masks is not None and hf_order is not None:
            rows = []
            for i, R in enumerate(R_masks):
                rows.append(apply_rset_row_mask(X[i : i + 1], R, hf_order)[0])
            X = np.array(rows)
        self.inner.fit(y_train, X)
        return self

    def predict(
        self,
        X_new: ArrayLike,
        R_set: FrozenSet[str] | None = None,
        hf_order: list[str] | None = None,
    ) -> np.ndarray:
        X = np.asarray(X_new, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if R_set is not None and hf_order is not None:
            X = apply_rset_row_mask(X, R_set, hf_order)
        return self.inner.predict(X)


class AlignMFESN:
    """MF-ESN reservoir readout on R_set-masked HF design (release-aligned competitor)."""

    def __init__(self, n_reservoir: int = 120, seed: int = 42) -> None:
        self.inner = MFESN(n_reservoir=n_reservoir, seed=seed)

    def fit(
        self,
        y_train: ArrayLike,
        X_train: ArrayLike,
        R_masks: list[FrozenSet[str]] | None = None,
        hf_order: list[str] | None = None,
    ) -> AlignMFESN:
        X = np.asarray(X_train, dtype=np.float64)
        if R_masks is not None and hf_order is not None:
            rows = []
            for i, R in enumerate(R_masks):
                rows.append(apply_rset_row_mask(X[i : i + 1], R, hf_order)[0])
            X = np.array(rows)
        self.inner.fit(y_train, X)
        return self

    def predict(
        self,
        X_new: ArrayLike,
        R_set: FrozenSet[str] | None = None,
        hf_order: list[str] | None = None,
    ) -> np.ndarray:
        X = np.asarray(X_new, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if R_set is not None and hf_order is not None:
            X = apply_rset_row_mask(X, R_set, hf_order)
        return self.inner.predict(X)
