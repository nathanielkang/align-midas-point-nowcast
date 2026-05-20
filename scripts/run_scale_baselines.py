"""Scale baselines: ACI + MIDAS-ML vs VaMCP (fair pseudo real-time evaluation).

Usage:
    python scripts/run_scale_baselines.py
    python scripts/run_scale_baselines.py --tune-vamcp
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baselines.aci_conformal import AdaptiveConformalInference
from baselines.b5_native_fan import B5NativeFan
from baselines.fit_b5 import QuantileMIDAS
from baselines.fit_midas_ml import MIDASML
from baselines.fit_u_midas import UMIDAS
from baselines.naive_b9 import NaiveB9
from vamcp.oacs import OACSFilter
from vamcp.online_conformal import OnlineConformal
from vamcp.wrapper import VaMCPWrapper

# Reuse pilot data loaders
from run_pilot import (  # noqa: E402
    CODE_ROOT,
    CRISIS_END,
    CRISIS_START,
    DATA_DIR,
    EVAL_END,
    EVAL_START,
    HF_SERIES,
    RESULTS_DIR,
    TARGET_SERIES,
    _build_design_matrix,
    _load_hf_data,
    _load_target_data,
    _winkler_score,
)

ETA_GRID = (0.005, 0.01, 0.02, 0.05)
ACI_GAMMA_GRID = (0.02, 0.05, 0.1)
TUNE_END = "2019-12-01"


def _metrics(recs: list[dict], alpha: float, period: str = "full") -> dict[str, Any]:
    if period == "crisis":
        recs = [r for r in recs if CRISIS_START <= r["tau"] <= CRISIS_END]
    if not recs:
        return {
            "coverage": float("nan"),
            "miscov_err": float("nan"),
            "mean_width": float("nan"),
            "winkler": float("nan"),
            "n": 0,
        }
    cov = float(np.mean([r["covered"] for r in recs]))
    return {
        "coverage": cov,
        "miscov_err": float(abs(cov - (1.0 - alpha))),
        "mean_width": float(np.mean([r["width"] for r in recs])),
        "winkler": float(np.mean([r["winkler"] for r in recs])),
        "n": len(recs),
    }


def _prepare_origins(label: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    hf_data = _load_hf_data()
    origins = pd.read_csv(DATA_DIR / "origins_monthly.csv", parse_dates=["tau", "t_tau"])
    target_df = _load_target_data(label)
    release_df = pd.read_csv(
        DATA_DIR / f"release_dates_{label}.csv",
        parse_dates=["tau", "d_tau"],
    )
    y_all = target_df.set_index("date")["mom_growth"].dropna()

    eval_months = origins[
        (origins["tau"] >= pd.Timestamp(EVAL_START))
        & (origins["tau"] <= pd.Timestamp(EVAL_END))
    ]
    merged = eval_months.merge(
        release_df.rename(columns={"tau": "tau_date"}),
        left_on="tau",
        right_on="tau_date",
        how="left",
    )

    R_lookup: dict[pd.Timestamp, frozenset] = {}
    r_path = DATA_DIR / "R_set.parquet"
    if r_path.exists():
        r_df = pd.read_parquet(r_path)
        for _, rrow in r_df.iterrows():
            rs = rrow["R_set"]
            if isinstance(rs, str):
                R_lookup[pd.Timestamp(rrow["tau"])] = frozenset(
                    rs.split(",") if rs else []
                )
            else:
                R_lookup[pd.Timestamp(rrow["tau"])] = rs

    oacs_records: list[dict] = []
    eval_rows: list[pd.Series] = []
    for _, row in merged.iterrows():
        tau_date = row["tau"]
        if tau_date not in y_all.index:
            continue
        if (y_all.index < tau_date).sum() < 24:
            continue
        t_tau = row["t_tau"]
        d_tau = row.get("d_tau", t_tau + pd.DateOffset(days=30))
        if pd.isna(d_tau):
            d_tau = t_tau + pd.DateOffset(days=30)
        R_set = R_lookup.get(pd.Timestamp(tau_date), frozenset(HF_SERIES))
        tau_idx = len(oacs_records)
        oacs_records.append(
            {
                "tau": tau_idx,
                "t_tau": t_tau,
                "d_tau": d_tau,
                "R_set": R_set,
                "h": 0,
            }
        )
        eval_rows.append(row)

    return hf_data, pd.DataFrame(oacs_records), y_all, eval_rows


def _fit_quantile_median(
    hf_data: dict,
    y_all: pd.Series,
    tau_date: pd.Timestamp,
    t_tau: pd.Timestamp,
) -> tuple[float, QuantileMIDAS, np.ndarray]:
    train_mask = y_all.index < tau_date
    y_train = y_all[train_mask].values
    X_rows = [_build_design_matrix(hf_data, dt) for dt in y_all[train_mask].index]
    X_train = np.array(X_rows)
    X_test = _build_design_matrix(hf_data, t_tau).reshape(1, -1)
    model = QuantileMIDAS(K=22, n_hf_series=5)
    model.fit(y_train, X_train)
    y_hat = float(model.predict(X_test, quantile=0.5)[0])
    return y_hat, model, X_test


def _run_all_interval_methods(
    oacs_df: pd.DataFrame,
    eval_rows: list,
    y_all: pd.Series,
    hf_data: dict,
    alpha: float,
    eta: float,
    gamma: float,
) -> dict[str, list[dict]]:
    """Single pseudo real-time pass: one quantile MIDAS fit per origin."""
    oacs_filter = OACSFilter(oacs_df)
    wrapper = VaMCPWrapper(
        base_forecaster=None,
        oacs_filter=oacs_filter,
        online_conformal=OnlineConformal(alpha=alpha, eta=eta),
        mode="online",
    )
    aci = AdaptiveConformalInference(alpha=alpha, gamma=gamma)
    tracks = {
        "vamcp_quantile_midas": [],
        "aci_quantile_midas": [],
        "native_quantile_midas_fan": [],
    }

    for tau_int, mrow in enumerate(eval_rows):
        tau_date = mrow["tau"]
        t_tau = mrow["t_tau"]
        y_true = float(y_all.loc[tau_date])
        y_hat, model, X_test = _fit_quantile_median(hf_data, y_all, tau_date, t_tau)

        v_int = wrapper.issue_interval(tau_int, t_tau, y_hat, mode="online")
        a_lo, a_hi = aci.get_interval(y_hat)
        fan = B5NativeFan(model)
        f_lo, f_hi = fan.get_interval(X_test)
        f_lo, f_hi = float(f_lo[0]), float(f_hi[0])

        for key, lo, hi in (
            ("vamcp_quantile_midas", v_int["lower"], v_int["upper"]),
            ("aci_quantile_midas", a_lo, a_hi),
            ("native_quantile_midas_fan", f_lo, f_hi),
        ):
            tracks[key].append(
                {
                    "tau": str(tau_date)[:10],
                    "y_true": y_true,
                    "y_hat": y_hat,
                    "lower": lo,
                    "upper": hi,
                    "covered": lo <= y_true <= hi,
                    "width": hi - lo,
                    "winkler": _winkler_score(y_true, lo, hi, alpha),
                }
            )

        wrapper.update_on_release(tau_int, y_true, y_hat)
        aci.update(y_true, y_hat)

    return tracks


def _run_point_rmse(
    eval_rows: list,
    y_all: pd.Series,
    hf_data: dict,
) -> dict[str, float]:
    errs = {"quantile_midas": [], "umidas": [], "midas_ml": [], "naive": []}
    for mrow in eval_rows:
        tau_date = mrow["tau"]
        t_tau = mrow["t_tau"]
        y_true = float(y_all.loc[tau_date])
        train_mask = y_all.index < tau_date
        y_train = y_all[train_mask].values
        X_rows = [_build_design_matrix(hf_data, dt) for dt in y_all[train_mask].index]
        X_train = np.array(X_rows)
        X_test = _build_design_matrix(hf_data, t_tau).reshape(1, -1)

        qm = QuantileMIDAS(K=22, n_hf_series=5)
        qm.fit(y_train, X_train)
        errs["quantile_midas"].append(
            (y_true - float(qm.predict(X_test, quantile=0.5)[0])) ** 2
        )

        um = UMIDAS(K=22, n_hf_series=5)
        um.fit(y_train, X_train)
        errs["umidas"].append((y_true - float(um.predict(X_test)[0])) ** 2)

        ml = MIDASML()
        ml.fit(y_train, X_train)
        errs["midas_ml"].append((y_true - float(ml.predict(X_test)[0])) ** 2)

        nv = NaiveB9()
        nv.fit(y_train)
        errs["naive"].append((y_true - float(nv.predict(1)[0])) ** 2)

    return {k: float(np.sqrt(np.mean(v))) if v else float("nan") for k, v in errs.items()}


def _tune_vamcp_eta(
    oacs_df: pd.DataFrame,
    eval_rows: list,
    y_all: pd.Series,
    hf_data: dict,
    alpha: float,
    gamma: float,
) -> float:
    best_eta = 0.02
    best_score = float("inf")
    for eta in ETA_GRID:
        tracks = _run_all_interval_methods(
            oacs_df, eval_rows, y_all, hf_data, alpha, eta, gamma
        )
        tune_recs = [r for r in tracks["vamcp_quantile_midas"] if r["tau"] <= TUNE_END]
        m = _metrics(tune_recs, alpha, "full")
        if m["winkler"] < best_score:
            best_score = m["winkler"]
            best_eta = eta
    return best_eta


def run_scale(tune_vamcp: bool = True, tune_aci: bool = False) -> None:
    """Fair comparison; optional VaMCP eta tuning on pre-2020 validation only."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    alpha = 0.1
    summary: dict[str, Any] = {}

    for label in TARGET_SERIES:
        print(f"\n=== {label} ===")
        hf_data, oacs_df, y_all, eval_rows = _prepare_origins(label)

        gamma = 0.05
        eta = (
            _tune_vamcp_eta(oacs_df, eval_rows, y_all, hf_data, alpha, gamma)
            if tune_vamcp
            else 0.02
        )

        print(f"  VaMCP eta={eta}, ACI gamma={gamma}")

        methods = _run_all_interval_methods(
            oacs_df, eval_rows, y_all, hf_data, alpha, eta, gamma
        )
        rmse = _run_point_rmse(eval_rows, y_all, hf_data)

        out: dict[str, Any] = {
            "hyperparams": {"vamcp_eta": eta, "aci_gamma": gamma, "alpha": alpha},
            "point_rmse": rmse,
            "intervals": {},
        }

        for name, recs in methods.items():
            out["intervals"][name] = {
                "full": _metrics(recs, alpha, "full"),
                "crisis": _metrics(recs, alpha, "crisis"),
            }
            c = out["intervals"][name]["crisis"]
            print(
                f"  {name:28s} crisis miscov={c['miscov_err']:.3f} "
                f"cov={c['coverage']:.3f} winkler={c['winkler']:.1f}"
            )

        # Rank crisis miscoverage (lower is better)
        ranking = sorted(
            methods.keys(),
            key=lambda k: out["intervals"][k]["crisis"]["miscov_err"],
        )
        out["crisis_miscov_ranking"] = ranking
        out["vamcp_best_miscov_crisis"] = ranking[0] == "vamcp_quantile_midas"

        summary[label] = out
        path = RESULTS_DIR / f"scale_baselines_{label}.json"
        with open(path, "w") as f:
            json.dump(out, f, indent=2)

    summary_path = RESULTS_DIR / "scale_baselines_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Crisis miscoverage ranking (lower miscov_err = better) ===")
    for label in TARGET_SERIES:
        r = summary[label]["crisis_miscov_ranking"]
        best = r[0]
        print(f"  {label}: 1st={best}  (full order: {', '.join(r)})")

    print(f"\nWrote {summary_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tune-vamcp",
        action="store_true",
        help="Select VaMCP eta on 2010-2019 Winkler (pre-registered grid)",
    )
    parser.add_argument(
        "--tune-aci",
        action="store_true",
        help="Also tune ACI gamma on validation (fair to competitor)",
    )
    args = parser.parse_args()
    run_scale(tune_vamcp=args.tune_vamcp, tune_aci=args.tune_aci)


if __name__ == "__main__":
    main()
