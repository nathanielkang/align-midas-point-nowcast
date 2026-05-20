"""Unit tests for OACS filter correctness (Definition 2)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vamcp.oacs import OACSFilter


def _base_origins(n: int = 20) -> pd.DataFrame:
    base = pd.Timestamp("2020-01-01")
    records = []
    for i in range(n):
        target = base + pd.DateOffset(months=i)
        t_tau = target - pd.tseries.offsets.BusinessDay(1)
        d_tau = target + pd.DateOffset(days=20)
        records.append({
            "tau": i,
            "t_tau": t_tau,
            "d_tau": d_tau,
            "R_set": frozenset(range(5)),
            "h": 0,
        })
    return pd.DataFrame(records)


class TestTemporalPrecedence:

    def test_temporal_precedence(self) -> None:
        origins_df = _base_origins(10)
        oacs = OACSFilter(origins_df)

        for tau in range(10):
            row = origins_df.loc[origins_df["tau"] == tau].iloc[0]
            pool = oacs.build_pool(tau, row["t_tau"], row["R_set"], h_tau=0)
            for k in pool:
                assert k < tau, f"k={k} >= tau={tau} violates temporal precedence"

    def test_future_months_never_in_pool(self) -> None:
        origins_df = _base_origins(10)
        oacs = OACSFilter(origins_df)

        tau = 5
        row = origins_df.loc[origins_df["tau"] == tau].iloc[0]
        pool = oacs.build_pool(tau, row["t_tau"], row["R_set"], h_tau=0)
        for k in pool:
            assert k < tau


class TestCausalRelease:

    def test_causal_release(self) -> None:
        origins_df = _base_origins(10)
        origins_df.loc[origins_df["tau"] == 3, "d_tau"] = pd.Timestamp("2025-12-31")
        oacs = OACSFilter(origins_df)

        for tau in range(4, 10):
            row = origins_df.loc[origins_df["tau"] == tau].iloc[0]
            pool = oacs.build_pool(tau, row["t_tau"], row["R_set"], h_tau=0)
            assert 3 not in pool, (
                f"Month 3 (d_3=2025-12-31) should be excluded at tau={tau}"
            )

    def test_recently_released_included(self) -> None:
        origins_df = _base_origins(10)
        oacs = OACSFilter(origins_df)

        tau = 5
        row = origins_df.loc[origins_df["tau"] == tau].iloc[0]
        pool = oacs.build_pool(tau, row["t_tau"], row["R_set"], h_tau=0)
        assert 0 in pool, "Month 0 (released long ago) should be in pool at tau=5"


class TestSchemaAlignment:

    def test_schema_alignment(self) -> None:
        origins_df = _base_origins(10)
        origins_df.at[2, "R_set"] = frozenset({0, 1, 2})
        oacs = OACSFilter(origins_df)

        for tau in range(3, 10):
            row = origins_df.loc[origins_df["tau"] == tau].iloc[0]
            R_tau = row["R_set"]
            pool = oacs.build_pool(tau, row["t_tau"], R_tau, h_tau=0)
            if R_tau != frozenset({0, 1, 2}):
                assert 2 not in pool, (
                    f"Month 2 (R={{0,1,2}}) should be excluded when "
                    f"R_tau={R_tau}"
                )

    def test_matching_schema_included(self) -> None:
        origins_df = _base_origins(10)
        origins_df.at[2, "R_set"] = frozenset({0, 1, 2})
        origins_df.at[7, "R_set"] = frozenset({0, 1, 2})
        oacs = OACSFilter(origins_df)

        row = origins_df.loc[origins_df["tau"] == 7].iloc[0]
        pool = oacs.build_pool(7, row["t_tau"], row["R_set"], h_tau=0)
        assert 2 in pool, "Month 2 with same R_set as tau=7 should be included"


class TestHorizonMatch:

    def test_horizon_match(self) -> None:
        origins_df = _base_origins(10)
        origins_df.at[4, "h"] = 1
        oacs = OACSFilter(origins_df)

        for tau in range(5, 10):
            row = origins_df.loc[origins_df["tau"] == tau].iloc[0]
            pool = oacs.build_pool(tau, row["t_tau"], row["R_set"], h_tau=0)
            assert 4 not in pool, (
                f"Month 4 (h=1) should be excluded when h_tau=0"
            )

    def test_same_horizon_included(self) -> None:
        origins_df = _base_origins(10)
        oacs = OACSFilter(origins_df)

        tau = 8
        row = origins_df.loc[origins_df["tau"] == tau].iloc[0]
        pool = oacs.build_pool(tau, row["t_tau"], row["R_set"], h_tau=0)
        assert len(pool) > 0, "Pool should not be empty for tau=8 with all h=0"


class TestAllConditionsJointly:

    def test_all_conditions_jointly(self) -> None:
        base = pd.Timestamp("2020-01-01")
        records = [
            {"tau": 0, "t_tau": base - pd.DateOffset(days=1),
             "d_tau": base + pd.DateOffset(days=20),
             "R_set": frozenset(range(5)), "h": 0},
            {"tau": 1, "t_tau": base + pd.DateOffset(months=1) - pd.DateOffset(days=1),
             "d_tau": base + pd.DateOffset(months=1, days=20),
             "R_set": frozenset(range(5)), "h": 0},
            {"tau": 2, "t_tau": base + pd.DateOffset(months=2) - pd.DateOffset(days=1),
             "d_tau": pd.Timestamp("2030-01-01"),
             "R_set": frozenset(range(5)), "h": 0},
            {"tau": 3, "t_tau": base + pd.DateOffset(months=3) - pd.DateOffset(days=1),
             "d_tau": base + pd.DateOffset(months=3, days=20),
             "R_set": frozenset({0, 1}), "h": 0},
            {"tau": 4, "t_tau": base + pd.DateOffset(months=4) - pd.DateOffset(days=1),
             "d_tau": base + pd.DateOffset(months=4, days=20),
             "R_set": frozenset(range(5)), "h": 1},
            {"tau": 5, "t_tau": base + pd.DateOffset(months=5) - pd.DateOffset(days=1),
             "d_tau": base + pd.DateOffset(months=5, days=20),
             "R_set": frozenset(range(5)), "h": 0},
        ]
        origins_df = pd.DataFrame(records)
        oacs = OACSFilter(origins_df)

        tau = 5
        row = origins_df.loc[origins_df["tau"] == tau].iloc[0]
        pool = oacs.build_pool(tau, row["t_tau"], row["R_set"], h_tau=0)

        assert 0 in pool, "Month 0: all conditions met"
        assert 1 in pool, "Month 1: all conditions met"
        assert 2 not in pool, "Month 2: d_2 >> t_5 (causal release fails)"
        assert 3 not in pool, "Month 3: R_3 != R_5 (schema alignment fails)"
        assert 4 not in pool, "Month 4: h_4=1 != h_5=0 (horizon match fails)"
        assert 5 not in pool, "Month 5: 5 == tau (temporal precedence fails)"


class TestEmptyPool:

    def test_empty_pool(self) -> None:
        origins_df = _base_origins(3)
        oacs = OACSFilter(origins_df)

        row = origins_df.loc[origins_df["tau"] == 0].iloc[0]
        pool = oacs.build_pool(0, row["t_tau"], row["R_set"], h_tau=0)
        assert pool == [], "Pool should be empty for the very first month"

    def test_empty_pool_all_schemas_differ(self) -> None:
        base = pd.Timestamp("2020-01-01")
        records = []
        for i in range(5):
            target = base + pd.DateOffset(months=i)
            records.append({
                "tau": i,
                "t_tau": target - pd.DateOffset(days=1),
                "d_tau": target + pd.DateOffset(days=20),
                "R_set": frozenset({i}),
                "h": 0,
            })
        origins_df = pd.DataFrame(records)
        oacs = OACSFilter(origins_df)

        for tau in range(5):
            row = origins_df.loc[origins_df["tau"] == tau].iloc[0]
            pool = oacs.build_pool(tau, row["t_tau"], row["R_set"], h_tau=0)
            assert pool == [], (
                f"Pool should be empty at tau={tau} when all schemas differ"
            )


class TestPoolGrowth:

    def test_pool_grows_over_time(self) -> None:
        origins_df = _base_origins(20)
        oacs = OACSFilter(origins_df)

        sizes: list[int] = []
        for tau in range(20):
            row = origins_df.loc[origins_df["tau"] == tau].iloc[0]
            pool = oacs.build_pool(tau, row["t_tau"], row["R_set"], h_tau=0)
            sizes.append(len(pool))

        for i in range(1, len(sizes)):
            assert sizes[i] >= sizes[i - 1], (
                f"Pool shrank from tau={i-1} (size={sizes[i-1]}) to "
                f"tau={i} (size={sizes[i]})"
            )

    def test_pool_size_equals_eligible_count(self) -> None:
        origins_df = _base_origins(10)
        oacs = OACSFilter(origins_df)

        tau = 9
        row = origins_df.loc[origins_df["tau"] == tau].iloc[0]
        pool = oacs.build_pool(tau, row["t_tau"], row["R_set"], h_tau=0)

        eligible = []
        for k in range(tau):
            k_row = origins_df.loc[origins_df["tau"] == k].iloc[0]
            if (k_row["d_tau"] <= row["t_tau"]
                    and k_row["R_set"] == row["R_set"]
                    and k_row["h"] == 0):
                eligible.append(k)

        assert sorted(pool) == sorted(eligible)
