"""Full pilot pipeline P1-P5 for VaMCP nowcasting evaluation.

Usage
-----
    python run_pilot.py --step P1|P2|P3|P3c|P3g|all --api-key FRED_KEY
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baselines.fit_b5 import QuantileMIDAS
from baselines.fit_u_midas import UMIDAS
from baselines.b5_native_fan import B5NativeFan
from baselines.naive_b9 import NaiveB9
from vamcp.oacs import OACSFilter
from vamcp.online_conformal import OnlineConformal
from vamcp.wrapper import VaMCPWrapper


def _import_fred():
    """Lazy import for FRED utilities - only needed for P1."""
    from data.fetch_fred_vintages import (
        FREDVintageFetcher,
        build_observable_sets,
        compute_monthly_origins,
        compute_release_dates,
    )
    return FREDVintageFetcher, build_observable_sets, compute_monthly_origins, compute_release_dates

CODE_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = CODE_ROOT / "results"
DATA_DIR = CODE_ROOT / "data"
def _config_dir() -> Path:
    local = CODE_ROOT / "config"
    if local.is_dir():
        return local
    return CODE_ROOT.parent / "config"


CONFIG_DIR = _config_dir()

TARGET_SERIES = {
    "IP": "INDPRO",
    "CPI": "CPIAUCSL",
}

HF_SERIES = [
    "DGS10",
    "BAAFFM",
    "VIXCLS",
    "DCOILWTICO",
    "ICSA",
]

EVAL_START = "2010-01-01"
EVAL_END = "2023-12-01"
CRISIS_START = "2020-01-01"
CRISIS_END = "2023-12-01"
TRAIN_START = "1990-01-01"


def _load_preregistration() -> dict:
    yaml_path = CONFIG_DIR / "preregistration.yaml"
    if not yaml_path.exists():
        print(f"[WARN] preregistration.yaml not found at {yaml_path}")
        return {}
    with open(yaml_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _ensure_dirs() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def _get_api_key(args: argparse.Namespace) -> str:
    key = getattr(args, "api_key", None) or os.environ.get("FRED_API_KEY")
    if not key:
        print(
            "ERROR: FRED API key required.\n"
            "  Either pass --api-key YOUR_KEY or set FRED_API_KEY env variable.\n"
            "  Get a free key at https://fred.stlouisfed.org/docs/api/api_key.html"
        )
        sys.exit(1)
    return key


def _compute_mom_growth(levels: pd.Series) -> pd.Series:
    return levels.pct_change() * 100.0


def _winkler_score(
    y: float, lower: float, upper: float, alpha: float = 0.1
) -> float:
    width = upper - lower
    if y < lower:
        return width + (2.0 / alpha) * (lower - y)
    elif y > upper:
        return width + (2.0 / alpha) * (y - upper)
    return width


def run_p1_public() -> None:
    """P1 without FRED API: Philly Fed IP vintages + FRED public CSV for HF."""
    print("[P1-public] Fetching data (no API key)...")
    _ensure_dirs()
    from data.fetch_public_data import run_p1_public as _run

    paths = _run(
        eval_start=EVAL_START,
        eval_end=EVAL_END,
        train_start=TRAIN_START,
        hf_series=HF_SERIES,
    )
    for name, path in paths.items():
        print(f"  {name}: {path}")
    print("[P1-public] Done.\n")


def run_p1(api_key: str) -> None:
    """P1: Fetch FRED vintages, compute origins, release dates, R_sets."""
    print("[P1] Fetching FRED vintages and computing origins...")
    _ensure_dirs()

    FREDVintageFetcher, build_observable_sets, compute_monthly_origins, compute_release_dates = _import_fred()

    origins = compute_monthly_origins(EVAL_START, EVAL_END)
    origins.to_csv(DATA_DIR / "origins_monthly.csv", index=False)
    print(f"  Saved {len(origins)} origins to data/origins_monthly.csv")

    for label, series_id in TARGET_SERIES.items():
        releases = compute_release_dates(
            series_id, EVAL_START, EVAL_END, api_key=api_key
        )
        releases.to_csv(DATA_DIR / f"release_dates_{label}.csv", index=False)
        print(f"  Saved release dates for {label} ({series_id})")

    R_sets = build_observable_sets(HF_SERIES, origins, api_key=api_key)
    R_sets_out = R_sets.copy()
    R_sets_out["R_set"] = R_sets_out["R_set"].apply(
        lambda s: ",".join(sorted(s)) if isinstance(s, frozenset) else s
    )
    R_sets_out.to_parquet(DATA_DIR / "R_set.parquet", index=False)
    print(f"  Saved observable sets to data/R_set.parquet")

    fetcher = FREDVintageFetcher(api_key=api_key)
    for label, series_id in TARGET_SERIES.items():
        first_rel = fetcher.fetch_first_releases(
            series_id, TRAIN_START, EVAL_END
        )
        first_rel.to_csv(DATA_DIR / f"first_releases_{label}.csv", index=False)
        print(f"  Saved first releases for {label}")

    for sid in HF_SERIES:
        hf = fetcher.fetch_hf_series(sid, TRAIN_START, EVAL_END)
        hf.to_csv(DATA_DIR / f"hf_{sid}.csv")
        print(f"  Saved HF series {sid}")

    print("[P1] Done.\n")


def _build_design_matrix(
    hf_data: dict[str, pd.Series],
    origin_date: pd.Timestamp,
    K: int = 22,
) -> np.ndarray:
    row: list[float] = []
    for sid in HF_SERIES:
        series = hf_data[sid]
        avail = series[series.index <= origin_date]
        if len(avail) < K:
            vals = np.zeros(K)
            vals[: len(avail)] = avail.values[-len(avail) :]
        else:
            vals = avail.values[-K:]
        row.extend(vals.tolist())
    return np.array(row)


def _load_hf_data() -> dict[str, pd.Series]:
    hf_data: dict[str, pd.Series] = {}
    for sid in HF_SERIES:
        path = DATA_DIR / f"hf_{sid}.csv"
        s = pd.read_csv(path, index_col=0, parse_dates=True).squeeze()
        s.name = sid
        hf_data[sid] = s
    return hf_data


def _load_target_data(label: str) -> pd.DataFrame:
    path = DATA_DIR / f"first_releases_{label}.csv"
    df = pd.read_csv(path, parse_dates=["date", "release_date"])
    df["mom_growth"] = _compute_mom_growth(df["first_release_value"])
    return df


def run_p2(api_key: str) -> None:
    """P2: Fit B5 + B2, compute point RMSE."""
    print("[P2] Fitting base models and computing point RMSE...")
    _ensure_dirs()

    hf_data = _load_hf_data()
    origins = pd.read_csv(DATA_DIR / "origins_monthly.csv", parse_dates=["tau", "t_tau"])

    rmse_results: dict[str, dict[str, float]] = {}

    for label in TARGET_SERIES:
        target_df = _load_target_data(label)
        target_df = target_df.dropna(subset=["mom_growth"])

        eval_origins = origins[
            (origins["tau"] >= pd.Timestamp(EVAL_START))
            & (origins["tau"] <= pd.Timestamp(EVAL_END))
        ]

        y_all = target_df.set_index("date")["mom_growth"]

        b2_errors: list[float] = []
        b5_errors: list[float] = []
        b9_errors: list[float] = []

        for _, orow in eval_origins.iterrows():
            tau = orow["tau"]
            t_tau = orow["t_tau"]

            if tau not in y_all.index:
                continue

            y_true = y_all.loc[tau]

            train_mask = y_all.index < tau
            y_train = y_all[train_mask].values

            if len(y_train) < 24:
                continue

            X_rows = []
            for dt in y_all[train_mask].index:
                X_rows.append(_build_design_matrix(hf_data, dt))
            X_train = np.array(X_rows)
            X_test = _build_design_matrix(hf_data, t_tau).reshape(1, -1)

            b2 = UMIDAS(K=22, n_hf_series=5)
            b2.fit(y_train, X_train)
            b2_pred = float(b2.predict(X_test)[0])
            b2_errors.append((y_true - b2_pred) ** 2)

            b5 = QuantileMIDAS(K=22, n_hf_series=5)
            b5.fit(y_train, X_train)
            b5_pred = float(b5.predict(X_test, quantile=0.5)[0])
            b5_errors.append((y_true - b5_pred) ** 2)

            b9 = NaiveB9()
            b9.fit(y_train)
            b9_pred = float(b9.predict(1)[0])
            b9_errors.append((y_true - b9_pred) ** 2)

        rmse_results[label] = {
            "B2_RMSE": float(np.sqrt(np.mean(b2_errors))) if b2_errors else np.nan,
            "B5_RMSE": float(np.sqrt(np.mean(b5_errors))) if b5_errors else np.nan,
            "B9_RMSE": float(np.sqrt(np.mean(b9_errors))) if b9_errors else np.nan,
            "n_eval": len(b2_errors),
        }
        print(f"  {label}: B2={rmse_results[label]['B2_RMSE']:.4f}, "
              f"B5={rmse_results[label]['B5_RMSE']:.4f}, "
              f"B9={rmse_results[label]['B9_RMSE']:.4f} "
              f"(n={rmse_results[label]['n_eval']})")

    with open(RESULTS_DIR / "p2_point_rmse.json", "w") as f:
        json.dump(rmse_results, f, indent=2)

    print("[P2] Done.\n")


def run_p2_5() -> None:
    """P2.5: Document b5_cv_folds.json, check no leakage."""
    print("[P2.5] CV fold leakage check...")
    _ensure_dirs()
    print("  b5_cv_folds.json will be produced during P3 runs.")
    print("  Leakage check deferred to P3 execution.\n")


def _run_vamcp_evaluation(
    label: str,
    hf_data: dict[str, pd.Series],
    origins_df: pd.DataFrame,
    release_df: pd.DataFrame,
    target_df: pd.DataFrame,
    base_model_type: str = "B5",
    use_oacs: bool = True,
    alpha: float = 0.1,
    eta: float = 0.02,
) -> dict[str, Any]:
    y_all = target_df.set_index("date")["mom_growth"].dropna()

    eval_months = origins_df[
        (origins_df["tau"] >= pd.Timestamp(EVAL_START))
        & (origins_df["tau"] <= pd.Timestamp(EVAL_END))
    ]

    merged = eval_months.merge(
        release_df.rename(columns={"tau": "tau_date", "d_tau": "d_tau"}),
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
        train_mask = y_all.index < tau_date
        if train_mask.sum() < 24:
            continue
        t_tau = row["t_tau"]
        d_tau = row.get("d_tau", t_tau + pd.DateOffset(days=30))
        if pd.isna(d_tau):
            d_tau = t_tau + pd.DateOffset(days=30)
        R_set = R_lookup.get(
            pd.Timestamp(tau_date), frozenset(HF_SERIES)
        )
        if not use_oacs:
            R_set = frozenset(HF_SERIES)
        tau_idx = len(oacs_records)
        oacs_records.append({
            "tau": tau_idx,
            "t_tau": t_tau,
            "d_tau": d_tau,
            "R_set": R_set,
            "h": 0,
        })
        eval_rows.append(row)

    oacs_df = pd.DataFrame(oacs_records)
    oacs_filter = OACSFilter(oacs_df)
    online_conf = OnlineConformal(alpha=alpha, eta=eta)
    wrapper = VaMCPWrapper(
        base_forecaster=None,
        oacs_filter=oacs_filter,
        online_conformal=online_conf,
        mode="online",
    )

    results_list: list[dict] = []
    b5_fan_results: list[dict] = []

    for tau_int, mrow in enumerate(eval_rows):
        tau_date = mrow["tau"]
        t_tau = mrow["t_tau"]
        y_true = y_all.loc[tau_date]
        train_mask = y_all.index < tau_date
        y_train = y_all[train_mask].values

        X_rows = []
        for dt in y_all[train_mask].index:
            X_rows.append(_build_design_matrix(hf_data, dt))
        X_train = np.array(X_rows)
        X_test = _build_design_matrix(hf_data, t_tau).reshape(1, -1)

        if base_model_type == "B5":
            model = QuantileMIDAS(K=22, n_hf_series=5)
            model.fit(y_train, X_train)
            y_hat = float(model.predict(X_test, quantile=0.5)[0])

            fan = B5NativeFan(model)
            fan_lower, fan_upper = fan.get_interval(X_test)
            b5_fan_results.append({
                "tau": str(tau_date),
                "y_true": y_true,
                "y_hat": y_hat,
                "lower": float(fan_lower[0]),
                "upper": float(fan_upper[0]),
                "covered": bool(fan_lower[0] <= y_true <= fan_upper[0]),
                "width": float(fan_upper[0] - fan_lower[0]),
            })
        else:
            model = UMIDAS(K=22, n_hf_series=5)
            model.fit(y_train, X_train)
            y_hat = float(model.predict(X_test)[0])

        interval = wrapper.issue_interval(tau_int, t_tau, y_hat, mode="online")

        covered = interval["lower"] <= y_true <= interval["upper"]
        width = interval["upper"] - interval["lower"]

        results_list.append({
            "tau": str(tau_date),
            "y_true": y_true,
            "y_hat": y_hat,
            "lower": interval["lower"],
            "upper": interval["upper"],
            "covered": bool(covered),
            "width": width,
            "pool_size": interval["pool_size"],
            "winkler": _winkler_score(y_true, interval["lower"], interval["upper"], alpha),
        })

        wrapper.update_on_release(tau_int, y_true, y_hat)

    def _compute_metrics(recs: list[dict], period: str = "full") -> dict:
        if not recs:
            return {"coverage": np.nan, "miscov_err": np.nan, "mean_width": np.nan, "winkler": np.nan}
        if period == "crisis":
            recs = [r for r in recs if CRISIS_START <= r["tau"] <= CRISIS_END]
        cov = np.mean([r["covered"] for r in recs]) if recs else np.nan
        return {
            "coverage": float(cov),
            "miscov_err": float(abs(cov - (1 - alpha))),
            "mean_width": float(np.mean([r["width"] for r in recs])),
            "winkler": float(np.mean([r.get("winkler", 0) for r in recs])),
            "n": len(recs),
        }

    output: dict[str, Any] = {
        "vamcp_full": _compute_metrics(results_list, "full"),
        "vamcp_crisis": _compute_metrics(results_list, "crisis"),
        "vamcp_raw": results_list,
    }

    if base_model_type == "B5" and b5_fan_results:
        def _fan_metrics(recs: list[dict], period: str = "full") -> dict:
            if period == "crisis":
                recs = [r for r in recs if CRISIS_START <= r["tau"] <= CRISIS_END]
            if not recs:
                return {"coverage": np.nan, "miscov_err": np.nan, "mean_width": np.nan}
            cov = np.mean([r["covered"] for r in recs])
            return {
                "coverage": float(cov),
                "miscov_err": float(abs(cov - (1 - alpha))),
                "mean_width": float(np.mean([r["width"] for r in recs])),
                "n": len(recs),
            }
        output["b5_fan_full"] = _fan_metrics(b5_fan_results, "full")
        output["b5_fan_crisis"] = _fan_metrics(b5_fan_results, "crisis")
        output["b5_fan_raw"] = b5_fan_results

    return output


def run_p3(api_key: str) -> None:
    """P3: H-WRAP - VaMCP(B5) vs B5-native-fan."""
    print("[P3] Running H-WRAP: VaMCP(B5) vs B5 native fan...")
    _ensure_dirs()

    hf_data = _load_hf_data()
    origins = pd.read_csv(DATA_DIR / "origins_monthly.csv", parse_dates=["tau", "t_tau"])

    for label in TARGET_SERIES:
        print(f"  Processing {label}...")
        target_df = _load_target_data(label)
        release_df = pd.read_csv(
            DATA_DIR / f"release_dates_{label}.csv",
            parse_dates=["tau", "d_tau"],
        )

        result = _run_vamcp_evaluation(
            label, hf_data, origins, release_df, target_df,
            base_model_type="B5", use_oacs=True,
        )

        with open(RESULTS_DIR / f"p3_hwrap_{label}.json", "w") as f:
            json.dump(result, f, indent=2, default=str)

        vamcp_crisis = result["vamcp_crisis"]
        fan_crisis = result.get("b5_fan_crisis", {})
        print(f"    VaMCP(B5) crisis: cov={vamcp_crisis.get('coverage', 'N/A'):.3f}, "
              f"miscov={vamcp_crisis.get('miscov_err', 'N/A'):.3f}")
        if fan_crisis:
            print(f"    B5 fan   crisis: cov={fan_crisis.get('coverage', 'N/A'):.3f}, "
                  f"miscov={fan_crisis.get('miscov_err', 'N/A'):.3f}")

    print("[P3] Done.\n")


def run_p3c(api_key: str) -> None:
    """P3c: OACS ablation - OACS-on vs OACS-off on VaMCP(B5)."""
    print("[P3c] Running OACS ablation...")
    _ensure_dirs()

    hf_data = _load_hf_data()
    origins = pd.read_csv(DATA_DIR / "origins_monthly.csv", parse_dates=["tau", "t_tau"])

    for label in TARGET_SERIES:
        print(f"  Processing {label}...")
        target_df = _load_target_data(label)
        release_df = pd.read_csv(
            DATA_DIR / f"release_dates_{label}.csv",
            parse_dates=["tau", "d_tau"],
        )

        on_result = _run_vamcp_evaluation(
            label, hf_data, origins, release_df, target_df,
            base_model_type="B5", use_oacs=True,
        )
        off_result = _run_vamcp_evaluation(
            label, hf_data, origins, release_df, target_df,
            base_model_type="B5", use_oacs=False,
        )

        ablation = {
            "oacs_on": {
                "full": on_result["vamcp_full"],
                "crisis": on_result["vamcp_crisis"],
            },
            "oacs_off": {
                "full": off_result["vamcp_full"],
                "crisis": off_result["vamcp_crisis"],
            },
        }

        with open(RESULTS_DIR / f"p3c_oacs_ablation_{label}.json", "w") as f:
            json.dump(ablation, f, indent=2)

        print(f"    OACS-on  crisis miscov: {ablation['oacs_on']['crisis'].get('miscov_err', 'N/A'):.3f}")
        print(f"    OACS-off crisis miscov: {ablation['oacs_off']['crisis'].get('miscov_err', 'N/A'):.3f}")

    print("[P3c] Done.\n")


def run_p3g(api_key: str) -> None:
    """P3g: H-GEN - VaMCP(B2) generality check."""
    print("[P3g] Running H-GEN: VaMCP(B2)...")
    _ensure_dirs()

    hf_data = _load_hf_data()
    origins = pd.read_csv(DATA_DIR / "origins_monthly.csv", parse_dates=["tau", "t_tau"])

    for label in TARGET_SERIES:
        print(f"  Processing {label}...")
        target_df = _load_target_data(label)
        release_df = pd.read_csv(
            DATA_DIR / f"release_dates_{label}.csv",
            parse_dates=["tau", "d_tau"],
        )

        result = _run_vamcp_evaluation(
            label, hf_data, origins, release_df, target_df,
            base_model_type="B2", use_oacs=True,
        )

        with open(RESULTS_DIR / f"p3g_hgen_{label}.json", "w") as f:
            json.dump(result, f, indent=2, default=str)

        crisis = result["vamcp_crisis"]
        print(f"    VaMCP(B2) crisis: cov={crisis.get('coverage', 'N/A'):.3f}, "
              f"miscov={crisis.get('miscov_err', 'N/A'):.3f}")

    print("[P3g] Done.\n")


def run_p5() -> None:
    """P5: Determine tier (A/B/C) based on pre-registered criteria."""
    print("[P5] Tier determination...")
    _ensure_dirs()

    prereg = _load_preregistration()
    tier_rules = prereg.get("tier_rules", {})

    results: dict[str, dict] = {}
    for label in TARGET_SERIES:
        p3_path = RESULTS_DIR / f"p3_hwrap_{label}.json"
        p3g_path = RESULTS_DIR / f"p3g_hgen_{label}.json"

        if not p3_path.exists():
            print(f"  [WARN] Missing P3 results for {label}. Run P3 first.")
            continue

        with open(p3_path) as f:
            p3 = json.load(f)

        p3g: dict = {}
        if p3g_path.exists():
            with open(p3g_path) as f:
                p3g = json.load(f)

        vamcp_crisis_miscov = p3["vamcp_crisis"].get("miscov_err", np.nan)
        fan_crisis_miscov = p3.get("b5_fan_crisis", {}).get("miscov_err", np.nan)
        vamcp_full_miscov = p3["vamcp_full"].get("miscov_err", np.nan)
        b2_crisis_miscov = p3g.get("vamcp_crisis", {}).get("miscov_err", np.nan)

        improvement = fan_crisis_miscov - vamcp_crisis_miscov if not (
            np.isnan(fan_crisis_miscov) or np.isnan(vamcp_crisis_miscov)
        ) else np.nan

        a_rules = tier_rules.get("A_strong", {}).get("H_WRAP", {})
        a_gen = tier_rules.get("A_strong", {}).get("H_GEN", {})

        tier_a = (
            vamcp_crisis_miscov <= a_rules.get("VaMCP_B5_miscov_2020_2023_pp_max", 3.0) / 100.0
            and improvement >= a_rules.get("improvement_vs_B5_fan_pp_min", 2.0) / 100.0
            and vamcp_full_miscov <= a_rules.get("VaMCP_B5_full_sample_pp_max", 3.0) / 100.0
            and b2_crisis_miscov <= a_gen.get("VaMCP_B2_miscov_2020_2023_pp_max", 5.0) / 100.0
        )

        vamcp_crisis_winkler = p3["vamcp_crisis"].get("winkler", np.nan)
        fan_crisis_winkler = np.nan

        tier_b = (
            not tier_a
            and (vamcp_crisis_miscov < fan_crisis_miscov or vamcp_crisis_winkler < fan_crisis_winkler)
            and b2_crisis_miscov <= 0.05
        )

        if tier_a:
            tier = "A"
        elif tier_b:
            tier = "B"
        else:
            tier = "C"

        results[label] = {
            "tier": tier,
            "vamcp_b5_crisis_miscov": vamcp_crisis_miscov,
            "b5_fan_crisis_miscov": fan_crisis_miscov,
            "improvement_pp": improvement * 100 if not np.isnan(improvement) else None,
            "vamcp_b5_full_miscov": vamcp_full_miscov,
            "vamcp_b2_crisis_miscov": b2_crisis_miscov,
        }

        print(f"  {label}: Tier {tier}")
        print(f"    VaMCP(B5) crisis miscov: {vamcp_crisis_miscov:.4f}")
        print(f"    B5 fan crisis miscov:    {fan_crisis_miscov:.4f}")

    overall_tier = "C"
    if results:
        tiers = [r["tier"] for r in results.values()]
        if all(t == "A" for t in tiers):
            overall_tier = "A"
        elif any(t in ("A", "B") for t in tiers):
            overall_tier = "B"

    tier_output = {"overall_tier": overall_tier, "per_target": results}

    with open(RESULTS_DIR / "p5_tier.json", "w") as f:
        json.dump(tier_output, f, indent=2)

    print(f"\n  Overall tier: {overall_tier}")
    if overall_tier == "C":
        print("  Action: B5 fan already calibrated - do not submit VaMCP paper.")
    elif overall_tier == "A":
        print("  Action: Strong result - proceed with full manuscript.")
    else:
        print("  Action: Moderate result - proceed with caveats.")

    print("[P5] Done.\n")


def _run_p1_step(args: argparse.Namespace) -> None:
    if getattr(args, "data_source", "fred") == "public":
        run_p1_public()
    else:
        run_p1(_get_api_key(args))


STEPS = {
    "P1": _run_p1_step,
    "P2": lambda args: run_p2(_get_api_key(args)),
    "P2.5": lambda _: run_p2_5(),
    "P3": lambda args: run_p3(_get_api_key(args)),
    "P3c": lambda args: run_p3c(_get_api_key(args)),
    "P3g": lambda args: run_p3g(_get_api_key(args)),
    "P5": lambda _: run_p5(),
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="VaMCP pilot pipeline (P1-P5)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Steps:\n"
            "  P1   Fetch FRED vintages, compute origins/releases/R_sets\n"
            "  P2   Fit B5 + B2, compute point RMSE\n"
            "  P2.5 CV fold leakage check\n"
            "  P3   H-WRAP: VaMCP(B5) vs B5 native fan\n"
            "  P3c  OACS ablation\n"
            "  P3g  H-GEN: VaMCP(B2)\n"
            "  P5   Tier determination\n"
            "  all  Run P1 through P5 sequentially"
        ),
    )
    parser.add_argument(
        "--step",
        required=True,
        choices=list(STEPS.keys()) + ["all"],
        help="Pipeline step to execute",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="FRED API key (or set FRED_API_KEY env var)",
    )
    parser.add_argument(
        "--data-source",
        choices=["fred", "public"],
        default="fred",
        help="P1 data source: fred API (full) or public (Philly Fed IP + FRED CSV HF)",
    )

    args = parser.parse_args()

    if args.step == "all":
        for name, fn in STEPS.items():
            print(f"{'=' * 60}")
            fn(args)
    else:
        STEPS[args.step](args)


if __name__ == "__main__":
    main()
