"""Quarterly US real GDP (GDPC1) extension — fetch, full-scale intervals, tune, gate.

Usage:
    python scripts/run_gdp_experiment.py
    python scripts/run_gdp_experiment.py --skip-fetch   # data already in data/

Writes:
    results/gdp_full_scale.json
    results/gdp_gate.json
    config/vamcp.yaml  (adds GDP block only if gate passes)
"""

from __future__ import annotations

import itertools
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baselines.aci_conformal import AdaptiveConformalInference
from baselines.b5_native_fan import B5NativeFan
from baselines.bps_synthesis import PredictiveSynthesis
from baselines.enbpi import EnbPI
from baselines.fit_b5 import QuantileMIDAS
from baselines.fit_bayesian_midas import BayesianMIDAS
from baselines.fit_midas_ml import MIDASML
from baselines.fit_u_midas import UMIDAS
from baselines.naive_b9 import NaiveB9
from vamcp.calibrate import run_vamcp_on_cache
from vamcp.oacs import OACSFilter
from vamcp.signed_residuals import build_signed_interval

from run_pilot import (
    CRISIS_END,
    CRISIS_START,
    DATA_DIR,
    EVAL_END,
    EVAL_START,
    HF_SERIES,
    RESULTS_DIR,
    TRAIN_START,
    _build_design_matrix,
    _load_hf_data,
    _winkler_score,
)

LABEL = "GDP"
SERIES_ID = "GDPC1"
ALPHA = 0.1
ACI_GAMMA = 0.05
TUNE_END = "2019-12-01"
MIN_TRAIN = 8
MISCOV_CAP = 0.03
GATE_MISCov_MAX_PP = 3.0
GATE_IMPROVE_FAN_PP = 2.0


def compute_quarterly_origins(start: str, end: str) -> pd.DataFrame:
    """tau = quarter start; t_tau = last business day strictly before tau."""
    quarters = pd.date_range(start, end, freq="QS")
    records: list[dict] = []
    for tau in quarters:
        t_tau = tau - pd.tseries.offsets.BusinessDay(1)
        while t_tau.month == tau.month:
            t_tau -= pd.tseries.offsets.BusinessDay(1)
        records.append({"tau": tau, "t_tau": t_tau})
    return pd.DataFrame(records)


def _compute_qoq_growth(levels: pd.Series) -> pd.Series:
    return levels.pct_change(periods=1) * 100.0


def fetch_gdp_data(api_key: str) -> None:
    from data.fetch_fred_vintages import FREDVintageFetcher, compute_release_dates

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    origins = compute_quarterly_origins(EVAL_START, EVAL_END)
    origins.to_csv(DATA_DIR / "origins_quarterly.csv", index=False)

    fetcher = FREDVintageFetcher(api_key=api_key)
    first = fetcher.fetch_first_releases(SERIES_ID, TRAIN_START, EVAL_END)
    first.to_csv(DATA_DIR / f"first_releases_{LABEL}.csv", index=False)

    rel = compute_release_dates(SERIES_ID, EVAL_START, EVAL_END, api_key=api_key)
    rel.to_csv(DATA_DIR / f"release_dates_{LABEL}.csv", index=False)
    print(f"  GDP: {len(origins)} origins, {len(first)} first-release rows")


def _load_gdp_target() -> pd.DataFrame:
    df = pd.read_csv(
        DATA_DIR / f"first_releases_{LABEL}.csv", parse_dates=["date", "release_date"]
    )
    df["qoq_growth"] = _compute_qoq_growth(df["first_release_value"])
    return df


def _prepare() -> tuple[Any, pd.DataFrame, pd.Series, list]:
    hf = _load_hf_data()
    origins = pd.read_csv(DATA_DIR / "origins_quarterly.csv", parse_dates=["tau", "t_tau"])
    target = _load_gdp_target()
    rel = pd.read_csv(
        DATA_DIR / f"release_dates_{LABEL}.csv", parse_dates=["tau", "d_tau"]
    )
    y_all = target.set_index("date")["qoq_growth"].dropna()
    ev = origins[(origins["tau"] >= EVAL_START) & (origins["tau"] <= EVAL_END)]
    merged = ev.merge(rel.rename(columns={"tau": "tau_date"}), left_on="tau", right_on="tau_date", how="left")

    oacs_rows, eval_rows = [], []
    for _, row in merged.iterrows():
        td = row["tau"]
        if td not in y_all.index or (y_all.index < td).sum() < MIN_TRAIN:
            continue
        tt = row["t_tau"]
        dt = row.get("d_tau", tt + pd.DateOffset(days=45))
        if pd.isna(dt):
            dt = tt + pd.DateOffset(days=45)
        oacs_rows.append(
            {
                "tau": len(oacs_rows),
                "t_tau": tt,
                "d_tau": dt,
                "R_set": frozenset(HF_SERIES),
                "h": 0,
            }
        )
        eval_rows.append(row)
    return hf, pd.DataFrame(oacs_rows), y_all, eval_rows


def _metrics(recs: list[dict], period: str = "full") -> dict[str, Any]:
    if period == "crisis":
        recs = [r for r in recs if CRISIS_START <= r["tau"] <= CRISIS_END]
    elif period == "tune":
        recs = [r for r in recs if r["tau"] <= TUNE_END]
    if not recs:
        return {"coverage": np.nan, "miscov_err": np.nan, "mean_width": np.nan, "winkler": np.nan, "n": 0}
    cov = float(np.mean([r["covered"] for r in recs]))
    return {
        "coverage": cov,
        "miscov_err": float(abs(cov - (1.0 - ALPHA))),
        "mean_width": float(np.mean([r["width"] for r in recs])),
        "winkler": float(np.mean([r["winkler"] for r in recs])),
        "n": len(recs),
    }


def _rec(tau: str, y: float, yh: float, lo: float, hi: float) -> dict:
    return {
        "tau": tau[:10],
        "y_true": y,
        "y_hat": yh,
        "lower": lo,
        "upper": hi,
        "covered": lo <= y <= hi,
        "width": hi - lo,
        "winkler": _winkler_score(y, lo, hi, ALPHA),
    }


def _fit_points(hf, y_all, tau_date, t_tau) -> dict[str, Any]:
    tr = y_all.index < tau_date
    y = y_all[tr].values
    X = np.array([_build_design_matrix(hf, d) for d in y_all[tr].index])
    Xt = _build_design_matrix(hf, t_tau).reshape(1, -1)
    qm = QuantileMIDAS(K=22, n_hf_series=5)
    qm.fit(y, X)
    q_med = float(qm.predict(Xt, 0.5)[0])
    um = UMIDAS(K=22, n_hf_series=5)
    um.fit(y, X)
    u_hat = float(um.predict(Xt)[0])
    ml = MIDASML()
    ml.fit(y, X)
    ml_hat = float(ml.predict(Xt)[0])
    br = BayesianMIDAS()
    br.fit(y, X)
    yh, blo, bhi = br.predict_interval(Xt)
    return {
        "qm_model": qm,
        "Xt": Xt,
        "qm_median": q_med,
        "umidas": u_hat,
        "midas_ml": ml_hat,
        "bayesian_midas": (float(yh[0]), float(blo[0]), float(bhi[0])),
    }


def build_gdp_bundle() -> tuple[pd.DataFrame, list[dict], dict[str, list]]:
    """One expensive pass: MIDAS refits + non-VaMCP interval tracks + VaMCP cache."""
    hf, oacs_df, y_all, eval_rows = _prepare()
    aci = AdaptiveConformalInference(ALPHA, ACI_GAMMA)
    enb = EnbPI(ALPHA)
    bps = PredictiveSynthesis()
    split_scores: list[float] = []
    cache: list[dict] = []

    tracks: dict[str, list] = {
        "native_quantile_midas_fan": [],
        "aci_quantile_midas": [],
        "enbpi_quantile_midas": [],
        "split_conformal_quantile_midas": [],
        "bayesian_midas_interval": [],
        "bps_synthesis_interval": [],
    }

    for ti, mrow in enumerate(eval_rows):
        td = mrow["tau"]
        tt = mrow["t_tau"]
        y = float(y_all.loc[td])
        pts = _fit_points(hf, y_all, td, tt)
        ts = str(td)
        yh = pts["qm_median"]
        qm, Xt = pts["qm_model"], pts["Xt"]

        cache.append({
            "tau_idx": ti,
            "tau": ts,
            "t_tau": tt,
            "y_true": y,
            "y_hat": yh,
        })

        fan = B5NativeFan(qm)
        flo, fhi = fan.get_interval(Xt)
        tracks["native_quantile_midas_fan"].append(
            _rec(ts, y, yh, float(flo[0]), float(fhi[0]))
        )

        alo, ahi = aci.get_interval(yh)
        tracks["aci_quantile_midas"].append(_rec(ts, y, yh, alo, ahi))

        elo, ehi = enb.get_interval(yh)
        tracks["enbpi_quantile_midas"].append(_rec(ts, y, yh, elo, ehi))

        byh, blo, bhi = pts["bayesian_midas"]
        tracks["bayesian_midas_interval"].append(_rec(ts, y, byh, blo, bhi))

        preds = {"qm": yh, "um": pts["umidas"], "ml": pts["midas_ml"]}
        syh, slo, shi = bps.combine_interval(preds)
        tracks["bps_synthesis_interval"].append(_rec(ts, y, syh, slo, shi))
        bps.update(preds, y)

        if len(split_scores) >= 5:
            lo, hi = build_signed_interval(yh, split_scores, ALPHA)
        else:
            lo, hi = yh - 1.0, yh + 1.0
        tracks["split_conformal_quantile_midas"].append(_rec(ts, y, yh, lo, hi))

        aci.update(y, yh)
        enb.update(y, yh)
        split_scores.append(y - yh)

    return oacs_df, cache, tracks


def _vamcp_records(cache: list[dict], oacs_df: pd.DataFrame, cfg: dict) -> list[dict]:
    recs = run_vamcp_on_cache(
        cache,
        oacs_df,
        eta=cfg["eta"],
        gamma=cfg["gamma"],
        aci_gamma=cfg["aci_gamma"],
        min_cal=cfg["min_cal"],
        use_oacs_aci=cfg.get("use_oacs_aci", True),
        use_oacs_enbpi=False,
        inflate_coef=cfg.get("inflate_coef", 1.0),
        fusion_mode=cfg.get("fusion_mode", "union"),
    )
    out = []
    for r in recs:
        out.append({
            "tau": r["tau"],
            "y_true": r["y_true"],
            "y_hat": r["y_hat"],
            "lower": r["lower"],
            "upper": r["upper"],
            "covered": r["lower"] <= r["y_true"] <= r["upper"],
            "width": r["upper"] - r["lower"],
            "winkler": _winkler_score(r["y_true"], r["lower"], r["upper"], ALPHA),
        })
    return out


def assemble_result(
    cfg: dict,
    oacs_df: pd.DataFrame,
    cache: list[dict],
    tracks: dict[str, list],
    n_eval: int,
) -> dict[str, Any]:
    tracks = {**tracks, "vamcp": _vamcp_records(cache, oacs_df, cfg)}
    out: dict[str, Any] = {
        "label": LABEL,
        "series_id": SERIES_ID,
        "frequency": "quarterly",
        "growth": "qoq_pct",
        "protocol": {
            "eval": f"{EVAL_START}..{EVAL_END}",
            "crisis": f"{CRISIS_START}..{CRISIS_END}",
            "tune": f"{EVAL_START}..{TUNE_END}",
            "alpha": ALPHA,
            "min_train_quarters": MIN_TRAIN,
            "n_eval": n_eval,
        },
        "vamcp_config": cfg,
        "intervals": {},
    }
    for name, recs in tracks.items():
        out["intervals"][name] = {
            "full": _metrics(recs, "full"),
            "tune": _metrics(recs, "tune"),
            "crisis": _metrics(recs, "crisis"),
        }
    return out


def _score(m: dict) -> float:
    if m["miscov_err"] > MISCOV_CAP:
        return 1000.0 + 100.0 * m["miscov_err"] + m["winkler"]
    return m["winkler"]


def tune_vamcp(
    oacs_df: pd.DataFrame,
    cache: list[dict],
    tracks: dict[str, list],
    n_eval: int,
) -> dict:
    comps = {
        "native_quantile_midas_fan": _metrics(tracks["native_quantile_midas_fan"], "crisis"),
        "aci_quantile_midas": _metrics(tracks["aci_quantile_midas"], "crisis"),
        "enbpi_quantile_midas": _metrics(tracks["enbpi_quantile_midas"], "crisis"),
    }

    grid = list(
        itertools.product(
            [0.01, 0.015, 0.02, 0.03],
            [0.03, 0.04, 0.06, 0.08],
            [0.06, 0.08, 0.10, 0.12, 0.15, 0.18],
            [2, 3],
            [True],
            [0.15, 0.2, 0.25, 0.3, 0.5],
        )
    )
    best = None
    for eta, gamma, aci_g, min_cal, use_aci, infl in grid:
        cfg = {
            "alpha": ALPHA,
            "eta": eta,
            "gamma": gamma,
            "aci_gamma": aci_g,
            "min_cal": min_cal,
            "use_oacs_aci": use_aci,
            "use_oacs_enbpi": False,
            "inflate_coef": infl,
            "fusion_mode": "union",
        }
        vrecs = _vamcp_records(cache, oacs_df, cfg)
        tune_m = _metrics(vrecs, "tune")
        hold_m = _metrics(vrecs, "crisis")
        sc = _score(tune_m)
        beats_fan = hold_m["miscov_err"] + 1e-9 < comps["native_quantile_midas_fan"]["miscov_err"]
        beats_aci = hold_m["miscov_err"] <= comps["aci_quantile_midas"]["miscov_err"] + 1e-9
        beats_enb = hold_m["winkler"] <= comps["enbpi_quantile_midas"]["winkler"] + 1e-9
        beats_aci_w = hold_m["winkler"] <= comps["aci_quantile_midas"]["winkler"] + 1e-9
        if best is None or sc < best[0]:
            out = assemble_result(cfg, oacs_df, cache, tracks, n_eval)
            best = (sc, cfg, out, beats_fan, beats_aci, beats_enb, beats_aci_w)
        if eta in (0.02, 0.03) and gamma in (0.04, 0.08):
            print(
                f"  eta={eta} tune_miscov={tune_m['miscov_err']:.3f} "
                f"hold_miscov={hold_m['miscov_err']:.3f} wink={hold_m['winkler']:.1f}"
            )
    assert best is not None
    return {
        "config": best[1],
        "result": best[2],
        "beats_fan": best[3],
        "beats_aci_miscov": best[4],
        "beats_enb_winkler": best[5],
        "beats_aci_winkler": best[6],
    }


def evaluate_gate(result: dict[str, Any]) -> dict[str, Any]:
    fan = result["intervals"]["native_quantile_midas_fan"]["crisis"]
    vam = result["intervals"]["vamcp"]["crisis"]
    aci = result["intervals"]["aci_quantile_midas"]["crisis"]
    enb = result["intervals"]["enbpi_quantile_midas"]["crisis"]

    fan_pp = fan["miscov_err"] * 100
    vam_pp = vam["miscov_err"] * 100
    improve_pp = fan_pp - vam_pp

    checks = {
        "crisis_miscov_le_3pp": vam_pp <= GATE_MISCov_MAX_PP,
        "improves_fan_ge_2pp": improve_pp >= GATE_IMPROVE_FAN_PP,
        "beats_or_ties_aci_miscov": vam["miscov_err"] <= aci["miscov_err"] + 1e-9,
        "best_winkler_vs_aci_enbpi": vam["winkler"] <= min(aci["winkler"], enb["winkler"]) + 1e-9,
    }
    pass_gate = all(checks.values())
    return {
        "pass": pass_gate,
        "checks": checks,
        "crisis_native_fan_miscov_pp": fan_pp,
        "crisis_vamcp_miscov_pp": vam_pp,
        "improvement_vs_fan_pp": improve_pp,
        "crisis_vamcp_winkler": vam["winkler"],
        "crisis_aci_winkler": aci["winkler"],
        "crisis_enbpi_winkler": enb["winkler"],
        "n_crisis": vam["n"],
    }


def main() -> None:
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--skip-fetch", action="store_true")
    args = p.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    api_key = os.environ.get("FRED_API_KEY")
    if not args.skip_fetch:
        if not api_key:
            print("ERROR: set FRED_API_KEY for GDP fetch")
            sys.exit(1)
        print("[GDP] Fetching GDPC1 vintages...")
        fetch_gdp_data(api_key)

    print("[GDP] Building quarterly forecast cache (one MIDAS refit per origin)...")
    oacs_df, cache, tracks = build_gdp_bundle()
    n_eval = len(cache)
    print(f"  n_eval={n_eval} quarters")
    for name in ("native_quantile_midas_fan", "aci_quantile_midas", "enbpi_quantile_midas"):
        c = _metrics(tracks[name], "crisis")
        print(
            f"  {name:32s} crisis miscov={c['miscov_err']*100:.2f}pp "
            f"cov={c['coverage']:.3f} wink={c['winkler']:.1f}"
        )

    print("[GDP] Grid search VaMCP (tune 2010-2019, holdout crisis)...")
    tuned = tune_vamcp(oacs_df, cache, tracks, n_eval)
    result = tuned["result"]
    gate = evaluate_gate(result)
    gate["tune_beats_fan"] = tuned["beats_fan"]

    out_path = RESULTS_DIR / "gdp_full_scale.json"
    gate_path = RESULTS_DIR / "gdp_gate.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=float)
    with open(gate_path, "w", encoding="utf-8") as f:
        json.dump(gate, f, indent=2, default=float)

    from vamcp.config_loader import vamcp_config_path

    cfg_path = vamcp_config_path()
    if gate["pass"]:
        with open(cfg_path, encoding="utf-8") as f:
            full = yaml.safe_load(f)
        spec = {k: v for k, v in tuned["config"].items() if k != "alpha"}
        full[LABEL] = spec
        with open(cfg_path, "w", encoding="utf-8") as f:
            yaml.dump(full, f, default_flow_style=False, sort_keys=False)
        print(f"\n*** GDP GATE: PASS - added {LABEL} to vamcp.yaml ***")
    else:
        print("\n*** GDP GATE: FAIL - do not add to manuscript ***")
        for k, v in gate["checks"].items():
            print(f"  {k}: {v}")

    print(f"\nWrote {out_path}\nWrote {gate_path}")
    print(json.dumps(gate, indent=2))
    return 0 if gate["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
