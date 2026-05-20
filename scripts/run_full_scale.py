"""Full competitor portfolio: all scale baselines in one pseudo real-time pass.

Usage:
    python scripts/run_full_scale.py
    python scripts/run_full_scale.py --skip-slow   # skip Almon + MFESN refits
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baselines.aci_conformal import AdaptiveConformalInference
from baselines.b5_native_fan import B5NativeFan
from baselines.bps_synthesis import PredictiveSynthesis
from baselines.enbpi import EnbPI
from baselines.fit_almon_midas import AlmonMIDAS
from baselines.fit_b5 import QuantileMIDAS
from baselines.fit_bayesian_midas import BayesianMIDAS
from baselines.fit_midas_ml import MIDASML
from baselines.fit_mfesn import MFESN
from baselines.fit_u_midas import UMIDAS
from baselines.naive_b9 import NaiveB9
from vamcp.adaptive_conformal import AdaptiveSignedConformal
from vamcp.config_loader import load_vamcp_config
from vamcp.oacs import OACSFilter
from vamcp.oacs_aci import OACSSymmetricACI
from vamcp.oacs_enbpi import OACSMultiWindow
from vamcp.signed_residuals import build_signed_interval
from vamcp.wrapper import VaMCPWrapper

from run_pilot import (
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

ACI_GAMMA = 0.05
ALPHA = 0.1


def _make_vamcp_wrapper(label: str, oacs_f: OACSFilter) -> VaMCPWrapper:
    cfg = load_vamcp_config(label)
    oc = AdaptiveSignedConformal(
        alpha=cfg["alpha"], eta=cfg["eta"], gamma=cfg["gamma"]
    )
    oaci = (
        OACSSymmetricACI(alpha=cfg["alpha"], gamma=cfg["aci_gamma"])
        if cfg.get("use_oacs_aci", True)
        else None
    )
    oenb = OACSMultiWindow(alpha=cfg["alpha"]) if cfg.get("use_oacs_enbpi") else None
    return VaMCPWrapper(
        None,
        oacs_f,
        oc,
        mode="online",
        min_cal=cfg["min_cal"],
        oacs_aci=oaci,
        oacs_enbpi=oenb,
        inflate_coef=cfg.get("inflate_coef", 1.0),
        fusion_mode=cfg.get("fusion_mode", "union"),
    )


def _metrics(recs: list[dict], period: str = "full") -> dict[str, Any]:
    if period == "crisis":
        recs = [r for r in recs if CRISIS_START <= r["tau"] <= CRISIS_END]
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


def _prepare(label: str):
    hf = _load_hf_data()
    origins = pd.read_csv(DATA_DIR / "origins_monthly.csv", parse_dates=["tau", "t_tau"])
    target = _load_target_data(label)
    rel = pd.read_csv(DATA_DIR / f"release_dates_{label}.csv", parse_dates=["tau", "d_tau"])
    y_all = target.set_index("date")["mom_growth"].dropna()
    ev = origins[(origins["tau"] >= EVAL_START) & (origins["tau"] <= EVAL_END)]
    merged = ev.merge(rel.rename(columns={"tau": "tau_date"}), left_on="tau", right_on="tau_date", how="left")
    R_lookup: dict = {}
    rp = DATA_DIR / "R_set.parquet"
    if rp.exists():
        rdf = pd.read_parquet(rp)
        for _, row in rdf.iterrows():
            rs = row["R_set"]
            R_lookup[pd.Timestamp(row["tau"])] = (
                frozenset(rs.split(",")) if isinstance(rs, str) else rs
            )
    oacs_rows, eval_rows = [], []
    for _, row in merged.iterrows():
        td = row["tau"]
        if td not in y_all.index or (y_all.index < td).sum() < 24:
            continue
        tt = row["t_tau"]
        dt = row.get("d_tau", tt + pd.DateOffset(days=30))
        if pd.isna(dt):
            dt = tt + pd.DateOffset(days=30)
        R = R_lookup.get(pd.Timestamp(td), frozenset(HF_SERIES))
        oacs_rows.append({"tau": len(oacs_rows), "t_tau": tt, "d_tau": dt, "R_set": R, "h": 0})
        eval_rows.append(row)
    return hf, pd.DataFrame(oacs_rows), y_all, eval_rows


def _fit_all_points(hf, y_all, tau_date, t_tau, skip_slow: bool) -> dict[str, Any]:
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

    nv = NaiveB9()
    nv.fit(y)
    nv_hat = float(nv.predict(1)[0])

    out: dict[str, Any] = {
        "qm_model": qm,
        "Xt": Xt,
        "qm_median": q_med,
        "umidas": u_hat,
        "midas_ml": ml_hat,
        "naive": nv_hat,
    }

    if not skip_slow:
        alm = AlmonMIDAS(K=22, n_hf_series=5)
        alm.fit(y, X)
        out["almon_midas"] = float(alm.predict(Xt)[0])
        esn = MFESN(n_reservoir=80, seed=42)
        esn.fit(y, X)
        out["mfesn"] = float(esn.predict(Xt)[0])
    else:
        out["almon_midas"] = q_med
        out["mfesn"] = q_med

    br = BayesianMIDAS()
    br.fit(y, X)
    yh, lo, hi = br.predict_interval(Xt)
    out["bayesian_midas"] = (float(yh[0]), float(lo[0]), float(hi[0]))

    X_fin = X[:, : 3 * 22]
    Xt_fin = Xt[:, : 3 * 22]
    af = UMIDAS(K=22, n_hf_series=3)
    af.fit(y, X_fin)
    out["andreou_financial"] = float(af.predict(Xt_fin)[0])

    return out


def run_full(
    skip_slow: bool = False,
    targets: list[str] | None = None,
) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    labels = targets if targets is not None else list(TARGET_SERIES.keys())

    for label in labels:
        print(f"\n{'='*60}\n{label}\n{'='*60}")
        hf, oacs_df, y_all, eval_rows = _prepare(label)
        oacs_f = OACSFilter(oacs_df)

        tracks: dict[str, list] = {
            "vamcp": [],
            "native_quantile_midas_fan": [],
            "aci_quantile_midas": [],
            "enbpi_quantile_midas": [],
            "split_conformal_umidas": [],
            "split_conformal_quantile_midas": [],
            "bayesian_midas_interval": [],
            "bps_synthesis_interval": [],
        }
        point_err: dict[str, list] = {k: [] for k in [
            "quantile_midas", "umidas", "midas_ml", "naive", "almon_midas", "mfesn",
            "andreou_financial",
        ]}

        w_vamcp = _make_vamcp_wrapper(label, oacs_f)
        aci = AdaptiveConformalInference(ALPHA, ACI_GAMMA)
        enb = EnbPI(ALPHA)
        bps = PredictiveSynthesis()
        split_scores_um: list[float] = []
        split_scores_qm: list[float] = []

        for ti, mrow in enumerate(eval_rows):
            td = mrow["tau"]
            tt = mrow["t_tau"]
            y = float(y_all.loc[td])
            pts = _fit_all_points(hf, y_all, td, tt, skip_slow)
            ts = str(td)

            qm = pts["qm_model"]
            Xt = pts["Xt"]
            yh = pts["qm_median"]

            fan = B5NativeFan(qm)
            flo, fhi = fan.get_interval(Xt)
            tracks["native_quantile_midas_fan"].append(
                _rec(ts, y, yh, float(flo[0]), float(fhi[0]))
            )

            vq = w_vamcp.issue_interval(ti, tt, yh)
            tracks["vamcp"].append(_rec(ts, y, yh, vq["lower"], vq["upper"]))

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

            if len(split_scores_um) >= 5:
                lo, hi = build_signed_interval(pts["umidas"], split_scores_um, ALPHA)
            else:
                lo, hi = pts["umidas"] - 1.0, pts["umidas"] + 1.0
            tracks["split_conformal_umidas"].append(_rec(ts, y, pts["umidas"], lo, hi))

            if len(split_scores_qm) >= 5:
                lo, hi = build_signed_interval(yh, split_scores_qm, ALPHA)
            else:
                lo, hi = yh - 1.0, yh + 1.0
            tracks["split_conformal_quantile_midas"].append(_rec(ts, y, yh, lo, hi))

            w_vamcp.update_on_release(ti, y, yh)
            aci.update(y, yh)
            enb.update(y, yh)
            split_scores_um.append(y - pts["umidas"])
            split_scores_qm.append(y - yh)

            for k, pred in [
                ("quantile_midas", yh),
                ("umidas", pts["umidas"]),
                ("midas_ml", pts["midas_ml"]),
                ("naive", pts["naive"]),
                ("almon_midas", pts["almon_midas"]),
                ("mfesn", pts["mfesn"]),
                ("andreou_financial", pts["andreou_financial"]),
            ]:
                point_err[k].append((y - pred) ** 2)

        out: dict[str, Any] = {
            "protocol": {
                "eval": f"{EVAL_START}..{EVAL_END}",
                "crisis": f"{CRISIS_START}..{CRISIS_END}",
                "alpha": ALPHA,
                "vamcp_config": load_vamcp_config(label),
                "aci_gamma": ACI_GAMMA,
                "skip_slow": skip_slow,
            },
            "point_rmse": {k: float(np.sqrt(np.mean(v))) for k, v in point_err.items()},
            "point_rmse_crisis": {},
            "intervals": {},
        }

        for name, recs in tracks.items():
            out["intervals"][name] = {
                "full": _metrics(recs, "full"),
                "crisis": _metrics(recs, "crisis"),
            }
            c = out["intervals"][name]["crisis"]
            print(
                f"  {name:32s} crisis miscov={c['miscov_err']:.3f} "
                f"cov={c['coverage']:.3f} wink={c['winkler']:.1f}"
            )

        crisis_idx = [i for i, m in enumerate(eval_rows) if CRISIS_START <= str(m["tau"])[:10] <= CRISIS_END]
        for k in point_err:
            ce = [point_err[k][i] for i in crisis_idx if i < len(point_err[k])]
            out["point_rmse_crisis"][k] = float(np.sqrt(np.mean(ce))) if ce else np.nan

        rank = sorted(tracks.keys(), key=lambda n: out["intervals"][n]["crisis"]["miscov_err"])
        out["crisis_miscov_ranking"] = rank
        summary[label] = out
        with open(RESULTS_DIR / f"full_scale_{label}.json", "w") as f:
            json.dump(out, f, indent=2)

    summary_path = RESULTS_DIR / "full_scale_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    _write_latex_tables(summary, labels)
    print(f"\nDone. See {RESULTS_DIR / 'full_scale_summary.json'}")


def _write_latex_tables(summary: dict, labels: list[str]) -> None:
    """Machine-readable table rows for manuscript update."""
    rows = []
    for label in labels:
        s = summary[label]
        for method, periods in s["intervals"].items():
            for per in ("full", "crisis"):
                m = periods[per]
                rows.append({
                    "target": label,
                    "method": method,
                    "period": per,
                    **m,
                })
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "full_scale_intervals.csv", index=False)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--skip-slow", action="store_true", help="Skip Almon+MFESN per-origin refit")
    p.add_argument(
        "--targets",
        nargs="+",
        choices=["IP", "CPI", "RSAFS", "HOUST", "UNRATE"],
        default=["IP", "CPI"],
    )
    args = p.parse_args()
    run_full(skip_slow=args.skip_slow, targets=args.targets)


if __name__ == "__main__":
    main()
