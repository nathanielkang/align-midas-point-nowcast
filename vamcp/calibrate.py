"""VaMCP calibration on cached point forecasts (fast hyperparameter search)."""

from __future__ import annotations

from typing import Any, Literal

from vamcp.adaptive_conformal import AdaptiveSignedConformal
from vamcp.oacs import OACSFilter
from vamcp.oacs_aci import OACSSymmetricACI
from vamcp.oacs_enbpi import OACSMultiWindow
from vamcp.online_conformal import OnlineConformal
from vamcp.wrapper import FusionMode, VaMCPWrapper


def make_conformal(
    adaptive: bool,
    alpha: float,
    eta: float,
    gamma: float,
) -> OnlineConformal | AdaptiveSignedConformal:
    if adaptive:
        return AdaptiveSignedConformal(alpha=alpha, eta=eta, gamma=gamma)
    return OnlineConformal(alpha=alpha, eta=eta)


def build_wrapper(
    oacs_df,
    *,
    alpha: float = 0.1,
    eta: float = 0.02,
    gamma: float = 0.05,
    adaptive: bool = True,
    min_cal: int = 5,
    use_oacs_aci: bool = False,
    aci_gamma: float = 0.05,
    use_oacs_enbpi: bool = False,
    inflate_coef: float = 1.0,
    fusion_mode: FusionMode = "union",
    mode: Literal["online", "split"] = "online",
) -> VaMCPWrapper:
    oacs_f = OACSFilter(oacs_df)
    oc = make_conformal(adaptive, alpha, eta, gamma)
    oaci = OACSSymmetricACI(alpha=alpha, gamma=aci_gamma) if use_oacs_aci else None
    oenb = OACSMultiWindow(alpha=alpha) if use_oacs_enbpi else None
    return VaMCPWrapper(
        None,
        oacs_f,
        oc,
        mode=mode,
        min_cal=min_cal,
        oacs_aci=oaci,
        oacs_enbpi=oenb,
        inflate_coef=inflate_coef,
        fusion_mode=fusion_mode,
    )


def run_vamcp_on_cache(
    cache: list[dict[str, Any]],
    oacs_df,
    *,
    alpha: float = 0.1,
    eta: float = 0.02,
    gamma: float = 0.05,
    adaptive: bool = True,
    min_cal: int = 5,
    use_oacs_aci: bool = False,
    aci_gamma: float = 0.05,
    use_oacs_enbpi: bool = False,
    inflate_coef: float = 1.0,
    fusion_mode: FusionMode = "union",
    mode: Literal["online", "split"] = "online",
) -> list[dict[str, Any]]:
    """Replay VaMCP intervals given precomputed (tau, y_hat, y_true, ...)."""
    wrapper = build_wrapper(
        oacs_df,
        alpha=alpha,
        eta=eta,
        gamma=gamma,
        adaptive=adaptive,
        min_cal=min_cal,
        use_oacs_aci=use_oacs_aci,
        aci_gamma=aci_gamma,
        use_oacs_enbpi=use_oacs_enbpi,
        inflate_coef=inflate_coef,
        fusion_mode=fusion_mode,
        mode=mode,
    )
    out: list[dict[str, Any]] = []
    for row in cache:
        ti = int(row["tau_idx"])
        tt = row["t_tau"]
        y_hat = float(row["y_hat"])
        y = float(row["y_true"])
        iv = wrapper.issue_interval(ti, tt, y_hat, mode=mode)
        covered = iv["lower"] <= y <= iv["upper"]
        out.append({
            "tau": row["tau"],
            "y_true": y,
            "y_hat": y_hat,
            "lower": iv["lower"],
            "upper": iv["upper"],
            "covered": covered,
            "width": iv["upper"] - iv["lower"],
            "pool_size": iv["pool_size"],
        })
        wrapper.update_on_release(ti, y, y_hat)
    return out
