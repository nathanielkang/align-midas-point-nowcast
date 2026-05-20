"""Audit observable R_set size vs design-matrix construction for IP eval origins.

The quantile/U-MIDAS design matrix always stacks all five HF_SERIES with K=22
lags (zero-padded when fewer than K observations exist). This script compares
that behavior to the vintage-aware R_set recorded at each origin.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from scripts.run_pilot import (  # noqa: E402
    DATA_DIR,
    EVAL_END,
    EVAL_START,
    HF_SERIES,
    RESULTS_DIR,
    _build_design_matrix,
    _load_hf_data,
)

K_LAGS = 22
TARGET_LABEL = sys.argv[1] if len(sys.argv) > 1 else "IP"


def _parse_r_set(val) -> frozenset[str]:
    if isinstance(val, str):
        return frozenset(s for s in val.split(",") if s)
    if isinstance(val, (set, frozenset, list)):
        return frozenset(val)
    return frozenset()


def _lag_diag(hf_data: dict[str, pd.Series], t_tau: pd.Timestamp) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for sid in HF_SERIES:
        series = hf_data[sid]
        avail = series[series.index <= t_tau]
        n = len(avail)
        padded = n < K_LAGS
        used = min(n, K_LAGS)
        out[sid] = {
            "n_avail": int(n),
            "lags_used": int(used),
            "zero_padded": bool(padded),
            "in_R_set": None,
        }
    return out


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    origins = pd.read_csv(DATA_DIR / "origins_monthly.csv", parse_dates=["tau", "t_tau"])
    eval_origins = origins[
        (origins["tau"] >= pd.Timestamp(EVAL_START))
        & (origins["tau"] <= pd.Timestamp(EVAL_END))
    ].copy()

    R_lookup: dict[pd.Timestamp, frozenset[str]] = {}
    r_df = pd.read_parquet(DATA_DIR / "R_set.parquet")
    for _, rrow in r_df.iterrows():
        R_lookup[pd.Timestamp(rrow["tau"])] = _parse_r_set(rrow["R_set"])

    hf_data = _load_hf_data()
    per_origin: list[dict] = []
    n_mismatch_rset = 0
    n_any_zero_pad = 0

    for _, row in eval_origins.iterrows():
        tau = pd.Timestamp(row["tau"])
        t_tau = pd.Timestamp(row["t_tau"])
        R_set = R_lookup.get(tau, frozenset(HF_SERIES))
        lag_by_series = _lag_diag(hf_data, t_tau)
        for sid in HF_SERIES:
            lag_by_series[sid]["in_R_set"] = sid in R_set

        X = _build_design_matrix(hf_data, t_tau)
        missing_from_r = sorted(set(HF_SERIES) - set(R_set))
        extra_in_r_not_in_matrix = []  # matrix always uses all HF_SERIES

        any_pad = any(v["zero_padded"] for v in lag_by_series.values())
        if any_pad:
            n_any_zero_pad += 1
        if len(R_set) != len(HF_SERIES):
            n_mismatch_rset += 1

        per_origin.append(
            {
                "tau": str(tau.date()),
                "t_tau": str(t_tau.date()),
                "R_set_size": len(R_set),
                "R_set_members": sorted(R_set),
                "design_matrix_n_series": len(HF_SERIES),
                "design_matrix_width": int(X.shape[0]),
                "expected_width": len(HF_SERIES) * K_LAGS,
                "missing_in_R_set_but_in_matrix": missing_from_r,
                "extra_in_R_set": extra_in_r_not_in_matrix,
                "lag_by_series": lag_by_series,
            }
        )

    summary = {
        "target": TARGET_LABEL,
        "eval_window": f"{EVAL_START}..{EVAL_END}",
        "n_eval_origins": len(per_origin),
        "n_origins_R_set_size_ne_5": n_mismatch_rset,
        "n_origins_any_series_zero_padded": n_any_zero_pad,
        "hf_series_order": HF_SERIES,
        "K_lags": K_LAGS,
        "note": (
            "_build_design_matrix always uses all HF_SERIES; R_set may omit "
            "series at an origin (OACS uses R_set separately)."
        ),
        "origins": per_origin,
    }

    out_path = RESULTS_DIR / f"audit_hf_missing_{TARGET_LABEL}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote {out_path} ({len(per_origin)} origins)")


if __name__ == "__main__":
    main()
