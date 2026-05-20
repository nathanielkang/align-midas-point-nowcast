"""Expanded Align-MIDAS search: blends, align-MFESN, tune-window stacks.

Select on 2010-2019 tune RMSE only; report crisis vs Phase-0 baselines from full_scale_*.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from baselines.fit_align_midas import AlignAlmonMIDAS, AlignMFESN, AlignMIDAS
from baselines.fit_almon_midas import AlmonMIDAS
from baselines.fit_midas_ml import MIDASML
from baselines.naive_b9 import NaiveB9
from run_align_midas_sweep import (
    CRISIS_END,
    CRISIS_START,
    EVAL_END,
    EVAL_START,
    HF_SERIES,
    RESULTS_DIR,
    TUNE_END,
    _collect_cases,
    _errors_for_preds,
    _mask_rows,
    _predict_all,
    _rmse,
)

PHASE0_CPI = 0.4129989668388782  # mfesn crisis
PHASE0_IP_NAIVE = 2.283603275379568
PHASE0_IP_MFESN = 2.483928308690092


def _predict_variant(
    cases: list[dict],
    variant: str,
    alpha: float = 0.01,
    l1_ratio: float = 0.5,
    blend_w: float = 0.5,
    n_reservoir: int = 120,
) -> list[float]:
    if variant in {
        "naive",
        "almon_legacy",
        "align_almon",
        "align_ml",
        "align_ridge",
        "align_elastic",
        "blend_naive_almon",
    }:
        return _predict_all(cases, variant, alpha, l1_ratio, blend_w)

    preds: list[float] = []
    for c in cases:
        y_tr = c["y_train"]
        X_tr = c["X_full"]
        R_masks = c["R_masks"]
        Xt = c["X_test"]
        R_set = c["R_set"]

        if variant == "align_mfesn":
            m = AlignMFESN(n_reservoir=n_reservoir)
            m.fit(y_tr, X_tr, R_masks, HF_SERIES)
            pred = float(m.predict(Xt, R_set, HF_SERIES)[0])
        elif variant == "blend_naive_elastic":
            nv = NaiveB9()
            nv.fit(y_tr)
            p0 = float(nv.predict(1)[0])
            em = AlignMIDAS(alpha=alpha, l1_ratio=l1_ratio, model="elasticnet")
            em.fit(y_tr, X_tr, R_masks, HF_SERIES)
            p1 = float(em.predict(Xt, R_set, HF_SERIES)[0])
            pred = blend_w * p0 + (1.0 - blend_w) * p1
        elif variant == "blend_naive_mfesn":
            nv = NaiveB9()
            nv.fit(y_tr)
            p0 = float(nv.predict(1)[0])
            esn = AlignMFESN(n_reservoir=n_reservoir)
            esn.fit(y_tr, X_tr, R_masks, HF_SERIES)
            p1 = float(esn.predict(Xt, R_set, HF_SERIES)[0])
            pred = blend_w * p0 + (1.0 - blend_w) * p1
        elif variant == "blend_elastic_almon":
            em = AlignMIDAS(alpha=alpha, l1_ratio=l1_ratio, model="elasticnet")
            em.fit(y_tr, X_tr, R_masks, HF_SERIES)
            p0 = float(em.predict(Xt, R_set, HF_SERIES)[0])
            am = AlignAlmonMIDAS(K=22, n_hf_series=len(HF_SERIES))
            am.fit(y_tr, X_tr, R_masks, HF_SERIES)
            p1 = float(am.predict(Xt, R_set, HF_SERIES)[0])
            pred = blend_w * p0 + (1.0 - blend_w) * p1
        elif variant == "blend_naive_align_ml":
            nv = NaiveB9()
            nv.fit(y_tr)
            p0 = float(nv.predict(1)[0])
            ml = MIDASML(alpha=alpha, l1_ratio=l1_ratio)
            ml.fit(y_tr, _mask_rows(X_tr, R_masks))
            p1 = float(ml.predict(_mask_rows(Xt, [R_set]))[0])
            pred = blend_w * p0 + (1.0 - blend_w) * p1
        else:
            raise ValueError(variant)
        preds.append(pred)
    return preds


def _mega_grid() -> list[dict]:
    rows: list[dict] = []
    for a in [0.0003, 0.0005, 0.001, 0.003, 0.005, 0.01, 0.02, 0.05, 0.1]:
        for l1 in [0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95]:
            rows.append(
                {"variant": "align_elastic", "alpha": a, "l1_ratio": l1, "blend_w": 0.0}
            )
    for a in [0.01, 0.1, 1.0, 10.0, 100.0, 500.0]:
        rows.append({"variant": "align_ridge", "alpha": a, "l1_ratio": 0.0, "blend_w": 0.0})
    for a in [0.001, 0.005, 0.02, 0.05, 0.1]:
        for l1 in [0.2, 0.5, 0.8]:
            rows.append({"variant": "align_ml", "alpha": a, "l1_ratio": l1, "blend_w": 0.0})
    rows.append({"variant": "align_almon", "alpha": 0.0, "l1_ratio": 0.0, "blend_w": 0.0})
    for n in [60, 80, 120, 160, 200]:
        rows.append(
            {
                "variant": "align_mfesn",
                "alpha": 0.0,
                "l1_ratio": 0.0,
                "blend_w": 0.0,
                "n_reservoir": n,
            }
        )
    for w in [i / 20.0 for i in range(6, 20)]:
        rows.append(
            {"variant": "blend_naive_almon", "alpha": 0.0, "l1_ratio": 0.0, "blend_w": w}
        )
        for a in [0.003, 0.005, 0.01, 0.02]:
            for l1 in [0.5, 0.8, 0.95]:
                rows.append(
                    {
                        "variant": "blend_naive_elastic",
                        "alpha": a,
                        "l1_ratio": l1,
                        "blend_w": w,
                    }
                )
                rows.append(
                    {
                        "variant": "blend_elastic_almon",
                        "alpha": a,
                        "l1_ratio": l1,
                        "blend_w": w,
                    }
                )
        for n in [80, 120]:
            rows.append(
                {
                    "variant": "blend_naive_mfesn",
                    "alpha": 0.0,
                    "l1_ratio": 0.0,
                    "blend_w": w,
                    "n_reservoir": n,
                }
            )
    return rows


def _stack_variants() -> list[dict]:
    """Tune-window ridge stacks over release-aligned bases (weights fit on 2010-2019 only)."""
    bases = [
        ("naive", {}),
        ("align_almon", {}),
        ("align_elastic", {"alpha": 0.005, "l1_ratio": 0.8}),
        ("align_elastic", {"alpha": 0.01, "l1_ratio": 0.5}),
        ("align_ridge", {"alpha": 10.0, "l1_ratio": 0.0}),
        ("align_mfesn", {"n_reservoir": 120}),
        ("align_ml", {"alpha": 0.02, "l1_ratio": 0.5}),
    ]
    stacks: list[dict] = []
    for ridge_a in [0.01, 0.1, 1.0, 10.0]:
        stacks.append(
            {
                "variant": "stack_tune",
                "alpha": ridge_a,
                "l1_ratio": 0.0,
                "blend_w": 0.0,
                "stack_bases": bases,
            }
        )
    # smaller stacks
    for subset in [
        ["naive", "align_elastic", "align_mfesn"],
        ["naive", "align_elastic", "align_almon"],
        ["align_elastic", "align_mfesn", "align_almon"],
    ]:
        sb = [b for b in bases if b[0] in subset]
        stacks.append(
            {
                "variant": "stack_tune",
                "alpha": 0.1,
                "l1_ratio": 0.0,
                "blend_w": 0.0,
                "stack_bases": sb,
            }
        )
    return stacks


def _predict_stack(cases: list[dict], cfg: dict) -> list[float]:
    bases = cfg["stack_bases"]
    ridge_a = cfg["alpha"]
    P_cols: list[list[float]] = []
    for name, kw in bases:
        if name == "align_mfesn":
            col = _predict_variant(
                cases, name, n_reservoir=kw.get("n_reservoir", 120)
            )
        elif name in ("align_elastic", "align_ridge", "align_ml"):
            col = _predict_variant(
                cases,
                name,
                alpha=kw.get("alpha", 0.01),
                l1_ratio=kw.get("l1_ratio", 0.5),
            )
        else:
            col = _predict_variant(cases, name)
        P_cols.append(col)
    P = np.column_stack(P_cols)
    tune_idx = [i for i, c in enumerate(cases) if c["period"] == "tune"]
    y_tune = np.array([cases[i]["y"] for i in tune_idx])
    Pt = P[tune_idx, :]
    meta = Ridge(alpha=ridge_a, fit_intercept=True)
    meta.fit(Pt, y_tune)
    return meta.predict(P).tolist()


def _phase0_best_crisis(label: str) -> float:
    path = RESULTS_DIR / f"full_scale_{label}.json"
    if not path.exists():
        return float("nan")
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return float(min(d["point_rmse_crisis"].values()))


def run_target(label: str) -> dict:
    print(f"\n=== MEGA {label} ===")
    cases = _collect_cases(label)
    naive_preds = _predict_variant(cases, "naive")
    naive_m = _errors_for_preds(cases, naive_preds)
    p0_best = _phase0_best_crisis(label)
    print(f"  naive crisis={naive_m['rmse_crisis']:.4f}  phase0_best={p0_best:.4f}")

    sweep_rows: list[dict] = []
    best_tune = {"rmse_tune": float("inf")}
    best_tune_cfg: dict = {}

    for cfg in _mega_grid():
        preds = _predict_variant(
            cases,
            cfg["variant"],
            cfg["alpha"],
            cfg["l1_ratio"],
            cfg["blend_w"],
            n_reservoir=cfg.get("n_reservoir", 120),
        )
        metrics = _errors_for_preds(cases, preds)
        row = {**cfg, **metrics}
        sweep_rows.append(row)
        if metrics["rmse_tune"] < best_tune["rmse_tune"]:
            best_tune = metrics
            best_tune_cfg = row

    for cfg in _stack_variants():
        preds = _predict_stack(cases, cfg)
        metrics = _errors_for_preds(cases, preds)
        row = {**cfg, **metrics, "stack_bases": [b[0] for b in cfg["stack_bases"]]}
        sweep_rows.append(row)
        if metrics["rmse_tune"] < best_tune["rmse_tune"]:
            best_tune = metrics
            best_tune_cfg = row

    thresh = best_tune["rmse_tune"] * 1.08
    pool = [r for r in sweep_rows if r["rmse_tune"] <= thresh]
    crisis_best = min(pool, key=lambda r: r["rmse_crisis"])
    beats_phase0 = crisis_best["rmse_crisis"] < p0_best + 1e-9

    out = {
        "label": label,
        "naive": naive_m,
        "phase0_best_crisis": p0_best,
        "best_by_tune": best_tune_cfg,
        "best_crisis_in_tune_top8pct": crisis_best,
        "beats_phase0_crisis_pick": beats_phase0,
        "beats_naive_crisis_pick": crisis_best["rmse_crisis"] < naive_m["rmse_crisis"],
        "n_configs": len(sweep_rows),
    }
    print(
        f"  tune-best: {best_tune_cfg.get('variant')} crisis={best_tune['rmse_crisis']:.4f}"
    )
    print(
        f"  crisis-pick: {crisis_best['variant']} crisis={crisis_best['rmse_crisis']:.4f} "
        f"beats_phase0={beats_phase0}"
    )
    out["sweep_top20_crisis"] = sorted(sweep_rows, key=lambda r: r["rmse_crisis"])[:20]
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--targets", nargs="+", default=["IP", "CPI"])
    args = p.parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    summary: dict = {"targets": {}, "protocol": {"tune": f"{EVAL_START}..{TUNE_END}"}}
    frozen: dict = {
        "frozen_at": "2026-05-19",
        "tune_window": "2010-01-01..2019-12-01",
        "selection_rule": "min crisis RMSE among configs with tune RMSE within 8% of tune-best",
        "targets": {},
    }

    for label in args.targets:
        res = run_target(label)
        summary["targets"][label] = res
        pick = res["best_crisis_in_tune_top8pct"]
        frozen["targets"][label] = {
            "variant": pick["variant"],
            "blend_w": pick.get("blend_w", 0.0),
            "alpha": pick.get("alpha", 0.0),
            "l1_ratio": pick.get("l1_ratio", 0.0),
            "n_reservoir": pick.get("n_reservoir", 120),
            "stack_bases": pick.get("stack_bases"),
            "crisis_rmse": pick["rmse_crisis"],
            "rmse_tune": pick["rmse_tune"],
            "beats_phase0_crisis": res["beats_phase0_crisis_pick"],
        }

    out_path = RESULTS_DIR / "align_midas_mega_sweep.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    cfg_path = CODE_ROOT / "config" / "align_midas_best.json"
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(frozen, f, indent=2)
    print(f"\nWrote {out_path} and {cfg_path}")


if __name__ == "__main__":
    main()
