from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd
from fredapi import Fred


class FREDVintageFetcher:
    """Fetch real-time vintage data from FRED for pseudo real-time evaluation."""

    def __init__(self, api_key: Optional[str] = None) -> None:
        key = api_key or os.environ.get("FRED_API_KEY")
        if not key:
            raise ValueError(
                "FRED API key required. Set FRED_API_KEY env var or pass api_key."
            )
        self._fred = Fred(api_key=key)

    def fetch_vintage(self, series_id: str, vintage_date: str) -> pd.Series:
        """Get a specific vintage of a FRED series."""
        df = self._fred.get_series_all_releases(series_id)
        vdate = pd.Timestamp(vintage_date)
        mask = df["realtime_start"] <= vdate
        vintage = df.loc[mask].drop_duplicates(subset=["date"], keep="last")
        return vintage.set_index("date")["value"]

    def fetch_first_releases(
        self, series_id: str, start: str, end: str
    ) -> pd.DataFrame:
        """For each observation period, get the FIRST published value and its release date.

        Returns DataFrame with columns [date, first_release_value, release_date].
        """
        df = self._fred.get_series_all_releases(series_id)
        df = df.rename(columns={"realtime_start": "release_date"})

        start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
        df = df[(df["date"] >= start_ts) & (df["date"] <= end_ts)]

        first = df.sort_values("release_date").drop_duplicates(
            subset=["date"], keep="first"
        )
        result = first[["date", "value", "release_date"]].rename(
            columns={"value": "first_release_value"}
        )
        return result.reset_index(drop=True)

    def fetch_hf_series(self, series_id: str, start: str, end: str) -> pd.Series:
        """Fetch a high-frequency (daily) series from FRED."""
        s = self._fred.get_series(
            series_id,
            observation_start=start,
            observation_end=end,
        )
        s.index = pd.DatetimeIndex(s.index)
        s.name = series_id
        return s.dropna()


def compute_monthly_origins(
    start: str, end: str, tz: str = "America/New_York"
) -> pd.DataFrame:
    """For each target month tau in [start, end], compute t_tau = last business day
    of the previous month (the forecast origin).

    Returns DataFrame with columns [tau, t_tau].
    """
    months = pd.date_range(start, end, freq="MS")
    records: list[dict] = []
    for tau in months:
        prev_month_end = tau - pd.tseries.offsets.BusinessDay(1)
        while prev_month_end.month == tau.month:
            prev_month_end -= pd.tseries.offsets.BusinessDay(1)
        records.append({"tau": tau, "t_tau": prev_month_end})
    df = pd.DataFrame(records)
    df["tau"] = pd.to_datetime(df["tau"])
    df["t_tau"] = pd.to_datetime(df["t_tau"])
    return df


def compute_release_dates(
    series_id: str, start: str, end: str, api_key: Optional[str] = None
) -> pd.DataFrame:
    """For each month, determine when the first release was published.

    Returns DataFrame with columns [tau, d_tau].
    """
    fetcher = FREDVintageFetcher(api_key=api_key)
    first_releases = fetcher.fetch_first_releases(series_id, start, end)
    result = first_releases[["date", "release_date"]].rename(
        columns={"date": "tau", "release_date": "d_tau"}
    )
    return result


def build_observable_sets(
    hf_series_ids: list[str],
    origins: pd.DataFrame,
    api_key: Optional[str] = None,
) -> pd.DataFrame:
    """For each origin t_tau, determine which HF series have at least one observation
    available by that date.

    Returns DataFrame with columns [tau, t_tau, R_set].
    """
    fetcher = FREDVintageFetcher(api_key=api_key)

    start_str = str(origins["t_tau"].min().date())
    end_str = str(origins["t_tau"].max().date())

    hf_data: dict[str, pd.Series] = {}
    for sid in hf_series_ids:
        hf_data[sid] = fetcher.fetch_hf_series(sid, start_str, end_str)

    records: list[dict] = []
    for _, row in origins.iterrows():
        t_tau = row["t_tau"]
        available = frozenset(
            sid for sid, s in hf_data.items() if (s.index <= t_tau).any()
        )
        records.append({"tau": row["tau"], "t_tau": t_tau, "R_set": available})

    return pd.DataFrame(records)
