"""Unit tests for Lemma 1/2 compliance: intervals use only causal information."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vamcp.oacs import OACSFilter
from vamcp.online_conformal import OnlineConformal
from vamcp.wrapper import VaMCPWrapper


def _make_origins(
    n: int = 20,
    seed: int = 123,
) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    base = pd.Timestamp("2020-01-01")
    records = []
    for i in range(n):
        target = base + pd.DateOffset(months=i)
        t_tau = target - pd.tseries.offsets.BusinessDay(1)
        delay = rng.randint(15, 46)
        d_tau = target + pd.DateOffset(days=delay)
        R_set = frozenset(range(5))
        records.append({
            "tau": i,
            "t_tau": t_tau,
            "d_tau": d_tau,
            "R_set": R_set,
            "h": 0,
        })
    return pd.DataFrame(records)


def _make_wrapper(
    origins_df: pd.DataFrame,
    alpha: float = 0.1,
    eta: float = 0.05,
) -> VaMCPWrapper:
    oacs = OACSFilter(origins_df)
    oc = OnlineConformal(alpha=alpha, eta=eta)
    return VaMCPWrapper(
        base_forecaster=None,
        oacs_filter=oacs,
        online_conformal=oc,
        mode="online",
    )


class TestSplitIntervalNoFutureData:

    def test_split_interval_uses_no_future_data(self) -> None:
        origins_df = _make_origins(20)
        oacs = OACSFilter(origins_df)
        oc = OnlineConformal(alpha=0.1, eta=0.05)
        wrapper = VaMCPWrapper(
            base_forecaster=None,
            oacs_filter=oacs,
            online_conformal=oc,
            mode="split",
        )
        rng = np.random.RandomState(99)

        for tau in range(10):
            row = origins_df.loc[origins_df["tau"] == tau].iloc[0]
            t_tau = row["t_tau"]
            R_tau = row["R_set"]
            y_hat = rng.normal(0.3, 0.5)
            y_true = y_hat + rng.normal(0, 0.3)

            pool = oacs.build_pool(tau, t_tau, R_tau, h_tau=0)

            for k in pool:
                k_row = origins_df.loc[origins_df["tau"] == k].iloc[0]
                assert k_row["d_tau"] <= t_tau, (
                    f"Pool member tau={k} with d_k={k_row['d_tau']} used at "
                    f"t_tau={t_tau} (d_k > t_tau violates Lemma 1)"
                )

            interval = wrapper.issue_interval(tau, t_tau, y_hat, mode="split")

            assert tau not in pool, (
                f"Current month tau={tau} must NOT be in its own pool"
            )
            assert tau not in wrapper.scores_, (
                f"e_tau (tau={tau}) must NOT be in scores at issuance time"
            )

            wrapper.update_on_release(tau, y_true, y_hat)


class TestOnlineIntervalStateCausal:

    def test_online_interval_state_is_causal(self) -> None:
        origins_df = _make_origins(15)
        wrapper = _make_wrapper(origins_df)
        rng = np.random.RandomState(77)

        for tau in range(12):
            row = origins_df.loc[origins_df["tau"] == tau].iloc[0]
            t_tau = row["t_tau"]
            y_hat = rng.normal(0.2, 0.4)
            y_true = y_hat + rng.normal(0, 0.3)

            state_before = wrapper.online_conformal.get_state()

            wrapper.issue_interval(tau, t_tau, y_hat, mode="online")

            assert tau not in wrapper.scores_, (
                f"e_{tau} was in state at issuance time"
            )

            state_at_issuance = wrapper.online_conformal.get_state()
            assert state_at_issuance == state_before, (
                "Online state changed between pre-issuance and post-issuance "
                "(no update should happen until d_tau)"
            )

            wrapper.update_on_release(tau, y_true, y_hat)

            state_after = wrapper.online_conformal.get_state()
            if tau > 0:
                assert state_after != state_before, (
                    "State should change after release update"
                )


class TestPoolExclusion:

    def test_pool_excludes_current_month(self) -> None:
        origins_df = _make_origins(10)
        oacs = OACSFilter(origins_df)

        for tau in range(10):
            row = origins_df.loc[origins_df["tau"] == tau].iloc[0]
            t_tau = row["t_tau"]
            R_tau = row["R_set"]
            pool = oacs.build_pool(tau, t_tau, R_tau, h_tau=0)
            assert tau not in pool, (
                f"Current month tau={tau} must not appear in its own pool"
            )

    def test_pool_excludes_unreleased_outcomes(self) -> None:
        base = pd.Timestamp("2020-01-01")
        records = []
        for i in range(10):
            target = base + pd.DateOffset(months=i)
            t_tau = target - pd.tseries.offsets.BusinessDay(1)
            if i == 5:
                d_tau = base + pd.DateOffset(months=20)
            else:
                d_tau = target + pd.DateOffset(days=20)
            records.append({
                "tau": i,
                "t_tau": t_tau,
                "d_tau": d_tau,
                "R_set": frozenset(range(5)),
                "h": 0,
            })
        origins_df = pd.DataFrame(records)
        oacs = OACSFilter(origins_df)

        for tau in range(6, 10):
            row = origins_df.loc[origins_df["tau"] == tau].iloc[0]
            t_tau = row["t_tau"]
            R_tau = row["R_set"]
            pool = oacs.build_pool(tau, t_tau, R_tau, h_tau=0)
            assert 5 not in pool, (
                f"Month 5 with far-future release d_5 should be excluded "
                f"from pool at tau={tau}"
            )
