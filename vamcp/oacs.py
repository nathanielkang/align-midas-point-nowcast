"""OACS (Origin-Aligned Conformal Scores) filtering — Definition 2."""

from __future__ import annotations

from typing import Any

import pandas as pd


class OACSFilter:
    """Filter calibration residuals by observable schema alignment.

    Implements Definition 2: a past origin k belongs to the calibration pool
    for origin tau iff it shares the same observable HF schema R, its target
    was released before tau's issue time, and horizon matches.

    Parameters
    ----------
    origins_df : pd.DataFrame
        Columns: tau (int), t_tau (issue time), d_tau (release time),
        R_set (frozenset of observable HF indices), h (horizon, default 0).
    """

    def __init__(self, origins_df: pd.DataFrame) -> None:
        required = {"tau", "t_tau", "d_tau", "R_set", "h"}
        missing = required - set(origins_df.columns)
        if missing:
            raise ValueError(f"origins_df missing columns: {missing}")
        self.origins_df = origins_df.copy().reset_index(drop=True)

    def build_pool(
        self,
        tau: int,
        t_tau: Any,
        R_tau: frozenset,
        h_tau: int = 0,
    ) -> list[int]:
        """Return indices k of origins satisfying OACS alignment.

        Conditions (Definition 2):
            1. k < tau                (strict temporal precedence)
            2. d_k <= t_tau           (target released before issue)
            3. R(t_k) == R(t_tau)     (schema match)
            4. h_k == h_tau == 0      (horizon match, restricted to h=0)

        Parameters
        ----------
        tau : int
            Current origin index.
        t_tau : comparable
            Issue time for origin tau.
        R_tau : frozenset
            Observable HF index set at t_tau.
        h_tau : int
            Forecast horizon (currently restricted to 0).

        Returns
        -------
        list[int]
            tau-values of qualifying past origins.
        """
        df = self.origins_df
        mask = (
            (df["tau"] < tau)
            & (df["d_tau"] <= t_tau)
            & (df["R_set"] == R_tau)
            & (df["h"] == h_tau)
        )
        return df.loc[mask, "tau"].tolist()
