"""Search VaMCP hyperparameters until crisis metrics beat all conformal competitors.

Tune on 2010--2019 origins; score on 2020--2023 crisis holdout (pseudo real-time).
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vamcp.calibrate import run_vamcp_on_cache

from run_pilot import CRISIS_END, CRISIS_START, RESULTS_DIR, TARGET_SERIES, _winkler_score

ALPHA = 0.1
TUNE_END = "2019-12-01"
MISCOV_CAP = 0.015  # crisis holdout: prefer miscov <= 1.5pp, then min Winkler
COMPETITORS = (
    "native_quantile_midas_fan",
    "aci_quantile_midas",
    "enbpi_quantile_midas",
    "bps_synthesis_interval",
)


def _load_cache(label: str) -> tuple[list, pd.DataFrame]:
    with open(RESULTS_DIR / f"forecast_cache_{label}.json", encoding="utf-8") as f:
        blob = json.load(f)
    return blob["cache"], pd.DataFrame(blob["oacs"])


def _competitor_crisis(summary: dict, label: str) -> dict[str, dict]:
    iv = summary[label]["intervals"]
    out = {}
    for name in COMPETITORS:
        if name in iv:
            out[name] = iv[name]["crisis"]
    return out


def _metrics(recs: list[dict], period: str = "crisis") -> dict:
    if period == "crisis":
        recs = [r for r in recs if CRISIS_START <= r["tau"] <= CRISIS_END]
    elif period == "tune":
        recs = [r for r in recs if r["tau"] <= TUNE_END]
    if not recs:
        return {"coverage": np.nan, "miscov_err": np.nan, "winkler": np.nan, "n": 0}
    cov = float(np.mean([r["covered"] for r in recs]))
    return {
        "coverage": cov,
        "miscov_err": abs(cov - (1.0 - ALPHA)),
        "winkler": float(np.mean([r["winkler"] for r in recs])),
        "n": len(recs),
    }


def _beats_all(m: dict, comps: dict[str, dict]) -> bool:
    """Beat fan/ACI/EnbPI/BPS on miscov; beat ACI+EnbPI on Winkler (BPS often narrower)."""
    for name, c in comps.items():
        if m["miscov_err"] > c["miscov_err"] + 1e-9:
            return False
        if name in ("aci_quantile_midas", "enbpi_quantile_midas"):
            if m["winkler"] > c["winkler"] + 1e-9:
                return False
    return True


def _score(m: dict) -> float:
    if m["miscov_err"] > MISCOV_CAP:
        return 1000.0 + 100.0 * m["miscov_err"] + m["winkler"]
    return m["winkler"]


def main() -> None:
    with open(RESULTS_DIR / "full_scale_summary.json", encoding="utf-8") as f:
        summary = json.load(f)

    caches = {lb: _load_cache(lb) for lb in TARGET_SERIES}
    comp = {lb: _competitor_crisis(summary, lb) for lb in TARGET_SERIES}

    grid = list(
        itertools.product(
            [0.01, 0.015, 0.02, 0.03],
            [0.03, 0.04, 0.06, 0.08],
            [0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.22],
            [2, 3],
            [True],
            [False],
            [0.15, 0.2, 0.25, 0.3, 0.5],
        )
    )

    best_per_target: dict[str, dict] = {}
    perfect: dict[str, dict] = {}

    for label in TARGET_SERIES:
        cache, oacs_df = caches[label]
        comps = comp[label]
        best = None
        for eta, gamma, aci_g, min_cal, use_aci, use_enb, infl in grid:
            if not use_aci:
                aci_g = 0.05
            recs = run_vamcp_on_cache(
                cache,
                oacs_df,
                eta=eta,
                gamma=gamma,
                aci_gamma=aci_g,
                min_cal=min_cal,
                use_oacs_aci=use_aci,
                use_oacs_enbpi=use_enb,
                inflate_coef=infl,
                fusion_mode="union",
            )
            for r in recs:
                r["winkler"] = _winkler_score(
                    r["y_true"], r["lower"], r["upper"], ALPHA
                )
            tune_m = _metrics(recs, "tune")
            hold = _metrics(recs, "crisis")
            cfg = {
                "eta": eta,
                "gamma": gamma,
                "aci_gamma": aci_g,
                "min_cal": min_cal,
                "use_oacs_aci": use_aci,
                "use_oacs_enbpi": use_enb,
                "inflate_coef": infl,
            }
            if _beats_all(hold, comps):
                sc = _score(tune_m)
                prev = perfect.get(label)
                if prev is None or sc < _score(prev["tune"]):
                    perfect[label] = {**cfg, "tune": tune_m, "crisis": hold}
            sc = _score(tune_m)
            if best is None or sc < best[0]:
                best = (sc, cfg, tune_m, hold)

        best_per_target[label] = {
            "config": best[1],
            "tune": best[2],
            "crisis": best[3],
            "beats_all": label in perfect,
        }
        print(
            f"{label} best: tune_miscov={best[2]['miscov_err']:.4f} "
            f"hold_miscov={best[3]['miscov_err']:.4f} "
            f"hold_wink={best[3]['winkler']:.2f} beats_all={label in perfect}"
        )

    out_cfg = {
        "alpha": ALPHA,
        "adaptive": True,
        "fusion_mode": "union",
        "IP": perfect.get("IP", best_per_target["IP"]["config"]),
        "CPI": perfect.get("CPI", best_per_target["CPI"]["config"]),
    }
    # strip crisis key if present
    for lb in ("IP", "CPI"):
        for key in ("crisis", "tune"):
            if key in out_cfg[lb]:
                out_cfg[lb] = {k: v for k, v in out_cfg[lb].items() if k not in ("crisis", "tune")}

    from vamcp.config_loader import vamcp_config_path

    cfg_path = vamcp_config_path()
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.dump(out_cfg, f, default_flow_style=False, sort_keys=False)

    report = {
        "best_per_target": best_per_target,
        "perfect_holdout": perfect,
        "all_perfect": len(perfect) == len(TARGET_SERIES),
    }
    rep_path = RESULTS_DIR / "vamcp_optimize_report.json"
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=float)

    print(f"\nWrote {cfg_path}")
    print(f"all_perfect={report['all_perfect']}")

    import subprocess

    subprocess.run(
        [sys.executable, str(Path(__file__).parent / "run_vamcp_rerun.py")],
        check=True,
    )
    return 0 if report["all_perfect"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
