"""VaMCPWrapper — main calibration wrapper combining OACS + conformal."""

from __future__ import annotations

from typing import Any, Literal

FusionMode = Literal[
    "union",
    "online_plus_pool",
    "online_only",
    "pool_then_online",
    "intersect",
]

from vamcp.adaptive_conformal import AdaptiveSignedConformal
from vamcp.oacs import OACSFilter
from vamcp.oacs_aci import OACSSymmetricACI
from vamcp.oacs_enbpi import OACSMultiWindow
from vamcp.online_conformal import OnlineConformal
from vamcp.signed_residuals import build_signed_interval


class VaMCPWrapper:
    """Post-model calibration wrapper for MIDAS point forecasters.

    Combines OACS filtering with either online (Angelopoulos et al., 2024) or split
    conformal inference to produce prediction intervals that respect the
    two-clock causality protocol (Lemma 1/2).

    Parameters
    ----------
    base_forecaster : Any
        The underlying MIDAS point forecaster (used for reference only;
        predictions are passed in externally).
    oacs_filter : OACSFilter
        Pre-configured OACS filter with origins metadata.
    online_conformal : OnlineConformal
        Online quantile tracker instance.
    mode : {'online', 'split'}
        Default conformal mode. Can be overridden per call.
    """

    def __init__(
        self,
        base_forecaster: Any,
        oacs_filter: OACSFilter,
        online_conformal: OnlineConformal,
        mode: Literal["online", "split"] = "online",
        min_cal: int = 5,
        oacs_aci: OACSSymmetricACI | None = None,
        oacs_enbpi: OACSMultiWindow | None = None,
        inflate_coef: float = 1.0,
        fusion_mode: FusionMode = "union",
    ) -> None:
        if mode not in ("online", "split"):
            raise ValueError(f"mode must be 'online' or 'split', got '{mode}'")
        self.base_forecaster = base_forecaster
        self.oacs_filter = oacs_filter
        self.online_conformal = online_conformal
        self.mode = mode
        self.min_cal = min_cal
        self.oacs_aci = oacs_aci
        self.oacs_enbpi = oacs_enbpi
        self.inflate_coef = inflate_coef
        allowed = (
            "union",
            "online_plus_pool",
            "online_only",
            "pool_then_online",
            "intersect",
        )
        if fusion_mode not in allowed:
            raise ValueError(
                f"fusion_mode must be one of {allowed}, got '{fusion_mode}'"
            )
        self.fusion_mode = fusion_mode
        self.scores_: dict[int, float] = {}
        self._last_bounds: tuple[float, float] | None = None

    def _effective_alpha(self) -> float:
        oc = self.online_conformal
        if isinstance(oc, AdaptiveSignedConformal):
            return float(oc.alpha_t)
        return float(getattr(oc, "alpha", 0.1))

    def issue_interval(
        self,
        tau: int,
        t_tau: Any,
        y_hat: float,
        mode: Literal["online", "split"] | None = None,
    ) -> dict:
        """Issue a prediction interval at origin tau.

        The interval is computed using only information available at t_tau
        (state S_{t_tau^-}), enforcing Lemma 1/2 causality.

        Parameters
        ----------
        tau : int
            Current origin index.
        t_tau : comparable
            Issue time for this origin.
        y_hat : float
            Point forecast from base model.
        mode : {'online', 'split'} or None
            Override default conformal mode for this call.

        Returns
        -------
        dict
            Keys: y_hat, lower, upper, pool_size, mode.
        """
        active_mode = mode if mode is not None else self.mode

        R_tau = self._get_R_tau(tau)
        pool = self.oacs_filter.build_pool(tau, t_tau, R_tau, h_tau=0)

        pool_sorted = sorted(k for k in pool if k in self.scores_)
        pool_scores = [self.scores_[k] for k in pool_sorted]
        pool_abs = [abs(float(s)) for s in pool_scores]
        on_lower, on_upper = self.online_conformal.get_interval(y_hat)
        alpha_eff = self._effective_alpha()
        if self.oacs_aci is not None:
            alpha_pool = float(self.oacs_aci.alpha_t)
        else:
            alpha_pool = alpha_eff

        if self.fusion_mode == "online_only":
            lower, upper = on_lower, on_upper
        elif self.fusion_mode == "pool_then_online":
            if pool_scores:
                lower, upper = build_signed_interval(
                    y_hat,
                    pool_scores,
                    alpha=alpha_pool,
                    inflate_coef=self.inflate_coef,
                )
            else:
                lower, upper = on_lower, on_upper
        elif self.fusion_mode == "online_plus_pool":
            lowers, uppers = [on_lower], [on_upper]
            if pool_scores:
                pl, pu = build_signed_interval(
                    y_hat,
                    pool_scores,
                    alpha=alpha_eff,
                    inflate_coef=self.inflate_coef,
                )
                lowers.append(pl)
                uppers.append(pu)
            lower = min(lowers)
            upper = max(uppers)
        elif self.fusion_mode == "intersect":
            if pool_scores:
                pl, pu = build_signed_interval(
                    y_hat,
                    pool_scores,
                    alpha=alpha_pool,
                    inflate_coef=self.inflate_coef,
                )
                lower = max(on_lower, pl)
                upper = min(on_upper, pu)
                if lower >= upper:
                    lower = min(on_lower, pl)
                    upper = max(on_upper, pu)
            else:
                lower, upper = on_lower, on_upper
        else:
            lowers, uppers = [on_lower], [on_upper]
            if len(pool_scores) >= self.min_cal:
                pl, pu = build_signed_interval(
                    y_hat,
                    pool_scores,
                    alpha=alpha_eff,
                    inflate_coef=self.inflate_coef,
                )
                lowers.append(pl)
                uppers.append(pu)
            elif pool_scores:
                pl, pu = build_signed_interval(
                    y_hat,
                    pool_scores,
                    alpha=alpha_eff,
                    inflate_coef=self.inflate_coef,
                )
                lowers.append(pl)
                uppers.append(pu)
            if self.oacs_aci is not None and pool_scores:
                sl, su = self.oacs_aci.interval_from_pool(y_hat, pool_scores)
                lowers.append(sl)
                uppers.append(su)
            if self.oacs_enbpi is not None and len(pool_abs) >= 3:
                el, eu = self.oacs_enbpi.interval_from_ordered_abs(y_hat, pool_abs)
                lowers.append(el)
                uppers.append(eu)
            lower = min(lowers)
            upper = max(uppers)
        self._last_bounds = (lower, upper)

        return {
            "y_hat": y_hat,
            "lower": lower,
            "upper": upper,
            "pool_size": len(pool),
            "mode": active_mode,
        }

    def update_on_release(self, tau: int, y_tau: float, y_hat: float) -> None:
        """Update state when Y_tau is released at d_tau.

        Computes the signed residual e = Y_tau - y_hat and stores it,
        then updates the online conformal tracker.

        Parameters
        ----------
        tau : int
            Origin whose target was just released.
        y_tau : float
            Observed true value.
        y_hat : float
            Point forecast that was issued for this origin.
        """
        assert tau not in self.scores_, (
            f"Causality violation: tau={tau} already has a score recorded."
        )
        e = y_tau - y_hat
        self.scores_[tau] = e
        oc = self.online_conformal
        if isinstance(oc, AdaptiveSignedConformal):
            oc.update(y_tau, y_hat)
        else:
            oc.update(e)
        if self.oacs_aci is not None and self._last_bounds is not None:
            lo, hi = self._last_bounds
            missed = not (lo <= y_tau <= hi)
            self.oacs_aci.alpha_t = float(
                __import__("numpy").clip(
                    self.oacs_aci.alpha_t
                    + self.oacs_aci.gamma
                    * (self.oacs_aci.alpha_target - float(missed)),
                    1e-3,
                    0.45,
                )
            )

    def _get_R_tau(self, tau: int) -> frozenset:
        """Look up the observable HF schema for origin tau."""
        df = self.oacs_filter.origins_df
        row = df.loc[df["tau"] == tau]
        if row.empty:
            raise KeyError(f"Origin tau={tau} not found in origins_df.")
        return row.iloc[0]["R_set"]
