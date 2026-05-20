from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize


def _pinball_loss(residuals: np.ndarray, q: float) -> float:
    return np.mean(np.where(residuals >= 0, q * residuals, (q - 1) * residuals))


def _objective(params: np.ndarray, X: np.ndarray, y: np.ndarray,
               q: float, lam: float) -> float:
    pred = X @ params[1:] + params[0]
    residuals = y - pred
    return _pinball_loss(residuals, q) + lam * np.sum(np.abs(params[1:]))


def _objective_grad(params: np.ndarray, X: np.ndarray, y: np.ndarray,
                    q: float, lam: float) -> np.ndarray:
    n = len(y)
    pred = X @ params[1:] + params[0]
    residuals = y - pred
    indicator = (residuals >= 0).astype(float)
    dL_dpred = -(indicator * q + (1 - indicator) * (q - 1)) / n
    grad = np.empty_like(params)
    grad[0] = dL_dpred.sum()
    grad[1:] = X.T @ dL_dpred + lam * np.sign(params[1:])
    return grad


class QuantileMIDAS:
    """Quantile MIDAS (B5): conditional quantile regression with MIDAS lag structure.

    For VaMCP, the median (q=0.5) serves as the point forecast.
    Native fan chart uses [q_lower, q_upper].
    """

    def __init__(
        self,
        quantiles: tuple[float, ...] = (0.1, 0.2, 0.5, 0.8, 0.9),
        K: int = 22,
        n_hf_series: int = 5,
        lambda_grid: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0),
    ) -> None:
        self.quantiles = quantiles
        self.K = K
        self.n_hf_series = n_hf_series
        self.lambda_grid = lambda_grid
        self.lambda_: float | None = None
        self.coef_: dict[float, np.ndarray] = {}
        self._intercepts: dict[float, float] = {}
        self._cv_folds: list[dict] | None = None

    def fit(
        self,
        y_train: ArrayLike,
        X_train: ArrayLike,
        cv_folds: int | None = None,
    ) -> QuantileMIDAS:
        y = np.asarray(y_train, dtype=np.float64)
        X = np.asarray(X_train, dtype=np.float64)
        n, p = X.shape

        if cv_folds is None:
            cv_folds = min(12, n // 4)

        self.lambda_ = self._select_lambda(y, X, cv_folds)

        for q in self.quantiles:
            intercept, coefs = self._fit_single(y, X, q, self.lambda_)
            self.coef_[q] = coefs
            self._intercepts[q] = intercept

        return self

    def predict(self, X_new: ArrayLike, quantile: float = 0.5) -> np.ndarray:
        X = np.asarray(X_new, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return X @ self.coef_[quantile] + self._intercepts[quantile]

    def predict_all_quantiles(self, X_new: ArrayLike) -> dict[float, np.ndarray]:
        return {q: self.predict(X_new, quantile=q) for q in self.quantiles}

    def get_native_fan(
        self, X_new: ArrayLike, lower_q: float = 0.1, upper_q: float = 0.9
    ) -> tuple[np.ndarray, np.ndarray]:
        lower = self.predict(X_new, quantile=lower_q)
        upper = self.predict(X_new, quantile=upper_q)
        return lower, upper

    @property
    def cv_folds_info(self) -> list[dict] | None:
        return self._cv_folds

    def _select_lambda(
        self, y: np.ndarray, X: np.ndarray, n_folds: int
    ) -> float:
        n = len(y)
        fold_size = max(1, n // (n_folds + 1))
        best_lam = self.lambda_grid[0]
        best_loss = np.inf
        fold_records: list[dict] = []

        for lam in self.lambda_grid:
            losses: list[float] = []
            for fold_idx in range(n_folds):
                val_end = n - fold_idx * fold_size
                val_start = val_end - fold_size
                if val_start < fold_size:
                    break
                train_idx = np.arange(val_start)
                val_idx = np.arange(val_start, val_end)

                y_tr, X_tr = y[train_idx], X[train_idx]
                y_val, X_val = y[val_idx], X[val_idx]

                intercept, coefs = self._fit_single(y_tr, X_tr, 0.5, lam)
                pred = X_val @ coefs + intercept
                loss = _pinball_loss(y_val - pred, 0.5)
                losses.append(loss)

                fold_records.append({
                    "lambda": lam,
                    "fold": fold_idx,
                    "train_indices": train_idx.tolist(),
                    "val_indices": val_idx.tolist(),
                    "pinball_loss": float(loss),
                })

            avg_loss = np.mean(losses) if losses else np.inf
            if avg_loss < best_loss:
                best_loss = avg_loss
                best_lam = lam

        self._cv_folds = fold_records
        return best_lam

    @staticmethod
    def _fit_single(
        y: np.ndarray, X: np.ndarray, q: float, lam: float
    ) -> tuple[float, np.ndarray]:
        p = X.shape[1]
        x0 = np.zeros(p + 1)

        result = minimize(
            _objective,
            x0,
            args=(X, y, q, lam),
            jac=_objective_grad,
            method="L-BFGS-B",
            options={"maxiter": 2000, "ftol": 1e-10},
        )
        params = result.x
        return params[0], params[1:]
