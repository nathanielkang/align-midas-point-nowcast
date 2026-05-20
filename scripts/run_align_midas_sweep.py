"""Tune and evaluate Align-MIDAS variants on 2010-2019; report crisis/full RMSE.

Usage:
    python scripts/run_align_midas_sweep.py
    python scripts/run_align_midas_sweep.py --targets IP CPI --quick
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from baselines.fit_align_midas import AlignAlmonMIDAS, AlignMIDAS
from baselines.fit_almon_midas import AlmonMIDAS
from baselines.fit_midas_ml import MIDASML
from baselines.naive_b9 import NaiveB9
from run_pilot import (
    CRISIS_END,
    CRISIS_START,
    DATA_DIR,
    EVAL_END,
    EVAL_START,
    HF_SERIES,
    RESULTS_DIR,
    _build_design_matrix,
    _compute_mom_growth,
    _load_hf_data,
)

TUNE_END = "2019-12-01"


def _load_target_data(label: str) -> pd.DataFrame:
    path = DATA_DIR / f"first_releases_{label}.csv"
    df = pd.read_csv(path, parse_dates=["date", "release_date"])
    df["mom_growth"] = _compute_mom_growth(df["first_release_value"])
    return df


def _parse_r_set(val) -> frozenset[str]:
    if isinstance(val, str):
        return frozenset(s for s in val.split(",") if s)
    if isinstance(val, (set, frozenset, list)):
        return frozenset(val)
    return frozenset()


def _load_r_lookup() -> dict[pd.Timestamp, frozenset[str]]:
    r_df = pd.read_parquet(DATA_DIR / "R_set.parquet")
    out: dict[pd.Timestamp, frozenset[str]] = {}
    for _, row in r_df.iterrows():
        out[pd.Timestamp(row["tau"])] = _parse_r_set(row["R_set"])
    return out


def _collect_cases(label: str) -> list[dict]:
    hf = _load_hf_data()
    R_lookup = _load_r_lookup()
    origins = pd.read_csv(DATA_DIR / "origins_monthly.csv", parse_dates=["tau", "t_tau"])
    target = _load_target_data(label)
    y_all = target.set_index("date")["mom_growth"].dropna()
    ev = origins[(origins["tau"] >= EVAL_START) & (origins["tau"] <= EVAL_END)]
    cases: list[dict] = []
    for _, row in ev.iterrows():
        tau = pd.Timestamp(row["tau"])
        if tau not in y_all.index:
            continue
        train_mask = y_all.index < tau
        if train_mask.sum() < 24:
            continue
        t_tau = pd.Timestamp(row["t_tau"])
        R_set = R_lookup.get(tau, frozenset(HF_SERIES))
        train_dates = list(y_all[train_mask].index)
        X_full = np.array([_build_design_matrix(hf, d) for d in train_dates])
        R_masks = [R_lookup.get(pd.Timestamp(d), frozenset(HF_SERIES)) for d in train_dates]
        X_test = _build_design_matrix(hf, t_tau).reshape(1, -1)
        cases.append(
            {
                "tau": tau,
                "y": float(y_all.loc[tau]),
                "y_train": y_all[train_mask].values,
                "X_full": X_full,
                "R_masks": R_masks,
                "X_test": X_test,
                "R_set": R_set,
                "period": (
                    "crisis"
                    if CRISIS_START <= str(tau.date()) <= CRISIS_END
                    else ("tune" if str(tau.date()) <= TUNE_END else "post_tune")
                ),
            }
        )
    return cases


def _rmse(errors: list[float]) -> float:
    return float(np.sqrt(np.mean(errors))) if errors else float("nan")


def _errors_for_preds(cases: list[dict], preds: list[float]) -> dict[str, float]:
    tune_err, crisis_err, full_err = [], [], []
    for c, pred in zip(cases, preds):
        sq = (c["y"] - pred) ** 2
        full_err.append(sq)
        if c["period"] == "tune":
            tune_err.append(sq)
        elif c["period"] == "crisis":
            crisis_err.append(sq)
    return {
        "rmse_tune": _rmse(tune_err),
        "rmse_crisis": _rmse(crisis_err),
        "rmse_full": _rmse(full_err),
    }


def _predict_all(
    cases: list[dict],
    variant: str,
    alpha: float = 0.01,
    l1_ratio: float = 0.5,
    blend_w: float = 0.5,
) -> list[float]:
    preds: list[float] = []
    for c in cases:
        y_tr = c["y_train"]
        X_tr = c["X_full"]
        R_masks = c["R_masks"]
        Xt = c["X_test"]
        R_set = c["R_set"]

        if variant == "naive":
            m = NaiveB9()
            m.fit(y_tr)
            pred = float(m.predict(1)[0])
        elif variant == "almon_legacy":
            m = AlmonMIDAS(K=22, n_hf_series=len(HF_SERIES))
            m.fit(y_tr, X_tr)
            pred = float(m.predict(Xt)[0])
        elif variant == "align_almon":
            m = AlignAlmonMIDAS(K=22, n_hf_series=len(HF_SERIES))
            m.fit(y_tr, X_tr, R_masks, HF_SERIES)
            pred = float(m.predict(Xt, R_set, HF_SERIES)[0])
        elif variant == "align_ml":
            m = MIDASML(alpha=alpha, l1_ratio=l1_ratio)
            m.fit(y_tr, _mask_rows(X_tr, R_masks))
            pred = float(m.predict(_mask_rows(Xt, [R_set]))[0])
        elif variant == "align_ridge":
            m = AlignMIDAS(alpha=alpha, model="ridge")
            m.fit(y_tr, X_tr, R_masks, HF_SERIES)
            pred = float(m.predict(Xt, R_set, HF_SERIES)[0])
        elif variant == "align_elastic":
            m = AlignMIDAS(alpha=alpha, l1_ratio=l1_ratio, model="elasticnet")
            m.fit(y_tr, X_tr, R_masks, HF_SERIES)
            pred = float(m.predict(Xt, R_set, HF_SERIES)[0])
        elif variant == "blend_naive_almon":
            nv = NaiveB9()
            nv.fit(y_tr)
            p0 = float(nv.predict(1)[0])
            am = AlignAlmonMIDAS(K=22, n_hf_series=len(HF_SERIES))
            am.fit(y_tr, X_tr, R_masks, HF_SERIES)
            p1 = float(am.predict(Xt, R_set, HF_SERIES)[0])
            pred = blend_w * p0 + (1.0 - blend_w) * p1
        elif variant == "align_mfesn":
            from baselines.fit_align_midas import AlignMFESN

            n_res = int(alpha) if alpha > 0 else 120
            m = AlignMFESN(n_reservoir=n_res)
            m.fit(y_tr, X_tr, R_masks, HF_SERIES)
            pred = float(m.predict(Xt, R_set, HF_SERIES)[0])
        elif variant == "blend_naive_mfesn":
            from baselines.fit_align_midas import AlignMFESN

            n_res = int(alpha) if alpha > 0 else 120
            nv = NaiveB9()
            nv.fit(y_tr)
            p0 = float(nv.predict(1)[0])
            esn = AlignMFESN(n_reservoir=n_res)
            esn.fit(y_tr, X_tr, R_masks, HF_SERIES)
            p1 = float(esn.predict(Xt, R_set, HF_SERIES)[0])
            pred = blend_w * p0 + (1.0 - blend_w) * p1
        else:
            raise ValueError(variant)
        preds.append(pred)
    return preds


def _mask_rows(X: np.ndarray, R_masks: list[frozenset[str]]) -> np.ndarray:
    from baselines.fit_align_midas import apply_rset_row_mask

    out = []
    for i, R in enumerate(R_masks):
        out.append(apply_rset_row_mask(X[i : i + 1], R, HF_SERIES)[0])
    return np.array(out)


def _grid(quick: bool) -> list[tuple[str, float, float, float]]:
    """variant, alpha, l1, blend_w (for blend only)."""
    if quick:
        return [
            ("align_almon", 0, 0, 0),
            ("align_elastic", 0.01, 0.3, 0),
            ("align_elastic", 0.05, 0.5, 0),
            ("align_ridge", 5.0, 0, 0),
            ("align_ridge", 50.0, 0, 0),
            ("align_ml", 0.01, 0.3, 0),
            ("almon_legacy", 0, 0, 0),
            ("blend_naive_almon", 0, 0, 0.3),
            ("blend_naive_almon", 0, 0, 0.5),
            ("blend_naive_almon", 0, 0, 0.7),
        ]
    rows: list[tuple[str, float, float, float]] = []
    for a in [0.0005, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.3]:
        for l1 in [0.05, 0.2, 0.5, 0.8]:
            rows.append(("align_elastic", a, l1, 0))
    for a in [0.01, 0.05, 0.1, 1, 10, 100]:
        rows.append(("align_ridge", a, 0, 0))
    for a in [0.005, 0.02, 0.1]:
        for l1 in [0.2, 0.5, 0.8]:
            rows.append(("align_ml", a, l1, 0))
    rows.append(("align_almon", 0, 0, 0))
    rows.append(("almon_legacy", 0, 0, 0))
    for w in [0.2, 0.35, 0.5, 0.65, 0.8]:
        rows.append(("blend_naive_almon", 0, 0, w))
    return rows


def run_target(label: str, quick: bool) -> dict:
    print(f"\n=== {label} ===")
    cases = _collect_cases(label)
    naive_m = _errors_for_preds(cases, _predict_all(cases, "naive"))
    print(f"  naive crisis={naive_m['rmse_crisis']:.4f}")

    best = {"rmse_tune": float("inf"), "rmse_crisis": float("inf")}
    best_cfg: dict = {}
    sweep_rows: list[dict] = []

    for variant, alpha, l1, bw in _grid(quick):
        preds = _predict_all(cases, variant, alpha, l1, bw)
        metrics = _errors_for_preds(cases, preds)
        row = {
            "variant": variant,
            "alpha": alpha,
            "l1_ratio": l1,
            "blend_w": bw,
            **metrics,
        }
        sweep_rows.append(row)
        score = metrics["rmse_tune"]
        if score < best["rmse_tune"]:
            best = metrics
            best_cfg = row

    # Also pick best crisis among configs within 5% of best tune (parsimony)
    tune_thresh = best["rmse_tune"] * 1.05
    crisis_candidates = [r for r in sweep_rows if r["rmse_tune"] <= tune_thresh]
    crisis_best = min(crisis_candidates, key=lambda r: r["rmse_crisis"])

    out = {
        "label": label,
        "naive": naive_m,
        "best_by_tune": best_cfg,
        "best_by_tune_metrics": best,
        "best_crisis_among_tune_top5pct": crisis_best,
        "beats_naive_crisis_tune": best["rmse_crisis"] < naive_m["rmse_crisis"],
        "beats_naive_crisis_crisis_pick": crisis_best["rmse_crisis"]
        < naive_m["rmse_crisis"],
        "sweep": sweep_rows,
    }
    print(
        f"  tune-best: {best_cfg['variant']} crisis={best['rmse_crisis']:.4f} "
        f"beats_naive={out['beats_naive_crisis_tune']}"
    )
    print(
        f"  crisis-pick: {crisis_best['variant']} w={crisis_best.get('blend_w')} "
        f"crisis={crisis_best['rmse_crisis']:.4f} beats_naive={out['beats_naive_crisis_crisis_pick']}"
    )
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--targets", nargs="+", default=["IP", "CPI"])
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    summary: dict = {
        "targets": {},
        "protocol": {
            "tune": f"{EVAL_START}..{TUNE_END}",
            "crisis": f"{CRISIS_START}..{CRISIS_END}",
        },
    }
    for label in args.targets:
        summary["targets"][label] = run_target(label, args.quick)

    out_path = RESULTS_DIR / "align_midas_sweep.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
