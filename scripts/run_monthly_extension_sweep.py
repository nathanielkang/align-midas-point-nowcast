"""Sweep monthly US macro targets: fetch, full-scale, VaMCP tune, manuscript gate.

Usage:
    python scripts/run_monthly_extension_sweep.py
    python scripts/run_monthly_extension_sweep.py --skip-fetch
"""

from __future__ import annotations

import itertools
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import vamcp.config_loader as _cfg_mod

_real_load_cfg = _cfg_mod.load_vamcp_config


def _load_cfg_fallback(target: str) -> dict:
    try:
        return _real_load_cfg(target)
    except (KeyError, TypeError):
        return _real_load_cfg("IP")


_cfg_mod.load_vamcp_config = _load_cfg_fallback

from run_full_scale import run_full
from run_vamcp_tune import _build_cache
from vamcp.calibrate import run_vamcp_on_cache

from run_pilot import (
    CRISIS_END,
    CRISIS_START,
    DATA_DIR,
    EVAL_END,
    EVAL_START,
    RESULTS_DIR,
    TRAIN_START,
    _winkler_score,
)

EXTENSION_TARGETS: dict[str, str] = {
    "PAYEMS": "PAYEMS",
    "RSAFS": "RSAFS",
    "HOUST": "HOUST",
    "UNRATE": "UNRATE",
    "DGORDER": "DGORDER",
}

ALPHA = 0.1
TUNE_END = "2019-12-01"
MISCOV_CAP = 0.03
GATE_MISCov_MAX_PP = 3.0
GATE_IMPROVE_FAN_PP = 2.0


def fetch_target(label: str, series_id: str, api_key: str) -> None:
    from data.fetch_fred_vintages import FREDVintageFetcher, compute_release_dates

    fetcher = FREDVintageFetcher(api_key=api_key)
    first = fetcher.fetch_first_releases(series_id, TRAIN_START, EVAL_END)
    first.to_csv(DATA_DIR / f"first_releases_{label}.csv", index=False)
    rel = compute_release_dates(series_id, EVAL_START, EVAL_END, api_key=api_key)
    rel.to_csv(DATA_DIR / f"release_dates_{label}.csv", index=False)
    print(f"  {label}: {len(first)} first-release rows")


def _metrics(recs: list[dict], period: str = "full") -> dict[str, Any]:
    if period == "crisis":
        recs = [r for r in recs if CRISIS_START <= r["tau"] <= CRISIS_END]
    elif period == "tune":
        recs = [r for r in recs if r["tau"] <= TUNE_END]
    if not recs:
        return {"coverage": np.nan, "miscov_err": np.nan, "winkler": np.nan, "n": 0}
    cov = float(np.mean([r["covered"] for r in recs]))
    return {
        "coverage": cov,
        "miscov_err": float(abs(cov - (1.0 - ALPHA))),
        "winkler": float(np.mean([r["winkler"] for r in recs])),
        "n": len(recs),
    }


def _score(m: dict) -> float:
    if m["miscov_err"] > MISCOV_CAP:
        return 1000.0 + 100.0 * m["miscov_err"] + m["winkler"]
    return m["winkler"]


def tune_vamcp(
    label: str, cache: list, oacs_df, comps: dict[str, dict]
) -> tuple[dict, list[dict]]:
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
        recs = run_vamcp_on_cache(
            cache,
            oacs_df,
            eta=eta,
            gamma=gamma,
            aci_gamma=aci_g,
            min_cal=min_cal,
            use_oacs_aci=use_aci,
            use_oacs_enbpi=False,
            inflate_coef=infl,
            fusion_mode="union",
        )
        for r in recs:
            r["winkler"] = _winkler_score(r["y_true"], r["lower"], r["upper"], ALPHA)
        tune_m = _metrics(recs, "tune")
        hold_m = _metrics(recs, "crisis")
        sc = _score(tune_m)
        cfg = {
            "eta": eta,
            "gamma": gamma,
            "aci_gamma": aci_g,
            "min_cal": min_cal,
            "use_oacs_aci": use_aci,
            "inflate_coef": infl,
            "fusion_mode": "union",
        }
        if best is None or sc < best[0]:
            best = (sc, cfg, recs, hold_m)
    assert best is not None
    return best[1], best[2]


def evaluate_gate(intervals: dict[str, Any]) -> dict[str, Any]:
    fan = intervals["native_quantile_midas_fan"]["crisis"]
    vam = intervals["vamcp"]["crisis"]
    aci = intervals["aci_quantile_midas"]["crisis"]
    enb = intervals["enbpi_quantile_midas"]["crisis"]
    fan_pp = fan["miscov_err"] * 100
    vam_pp = vam["miscov_err"] * 100
    checks = {
        "crisis_miscov_le_3pp": vam_pp <= GATE_MISCov_MAX_PP,
        "improves_fan_ge_2pp": (fan_pp - vam_pp) >= GATE_IMPROVE_FAN_PP,
        "beats_or_ties_aci_miscov": vam["miscov_err"] <= aci["miscov_err"] + 1e-9,
        "best_winkler_vs_aci_enbpi": vam["winkler"]
        <= min(aci["winkler"], enb["winkler"]) + 1e-9,
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "crisis_native_fan_miscov_pp": fan_pp,
        "crisis_vamcp_miscov_pp": vam_pp,
        "crisis_vamcp_winkler": vam["winkler"],
        "crisis_aci_winkler": aci["winkler"],
        "crisis_enbpi_winkler": enb["winkler"],
        "n_crisis": vam["n"],
    }


def run_one(label: str) -> dict[str, Any]:
    print(f"\n{'='*60}\n{label}\n{'='*60}")
    run_full(skip_slow=True, targets=[label])

    with open(RESULTS_DIR / f"full_scale_{label}.json", encoding="utf-8") as f:
        fs = json.load(f)
    comps = {
        "native_quantile_midas_fan": fs["intervals"]["native_quantile_midas_fan"]["crisis"],
        "aci_quantile_midas": fs["intervals"]["aci_quantile_midas"]["crisis"],
        "enbpi_quantile_midas": fs["intervals"]["enbpi_quantile_midas"]["crisis"],
    }
    for name in comps:
        c = comps[name]
        print(
            f"  pre-tune {name:28s} miscov={c['miscov_err']*100:.2f}pp "
            f"wink={c['winkler']:.1f}"
        )

    cache, oacs_df = _build_cache(label)
    cfg, vrecs = tune_vamcp(label, cache, oacs_df, comps)
    fs["intervals"]["vamcp_pre_ip_config"] = fs["intervals"]["vamcp"]
    fs["intervals"]["vamcp"] = {
        "full": _metrics(vrecs, "full"),
        "tune": _metrics(vrecs, "tune"),
        "crisis": _metrics(vrecs, "crisis"),
    }
    fs["vamcp_config_tuned"] = cfg
    gate = evaluate_gate(fs["intervals"])
    fs["gate"] = gate

    c = fs["intervals"]["vamcp"]["crisis"]
    print(
        f"  tuned VaMCP                  miscov={c['miscov_err']*100:.2f}pp "
        f"wink={c['winkler']:.1f} PASS={gate['pass']}"
    )
    out = RESULTS_DIR / f"extension_{label}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(fs, f, indent=2, default=float)
    return {"label": label, "gate": gate, "vamcp_crisis": c, "config": cfg}


def main() -> None:
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--skip-fetch", action="store_true")
    args = p.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    api_key = os.environ.get("FRED_API_KEY")

    if not args.skip_fetch:
        if not api_key:
            print("ERROR: set FRED_API_KEY")
            sys.exit(1)
        print("[sweep] Fetching FRED first releases...")
        for label, sid in EXTENSION_TARGETS.items():
            fetch_target(label, sid, api_key)

    rows: list[dict] = []
    for label in EXTENSION_TARGETS:
        rows.append(run_one(label))

    gdp_gate_path = RESULTS_DIR / "gdp_gate.json"
    gdp_row = None
    if gdp_gate_path.exists():
        gdp_row = json.loads(gdp_gate_path.read_text(encoding="utf-8"))
        gdp_row = {"label": "GDP", "gate": gdp_row}

    summary = {
        "targets": rows,
        "gdp": gdp_row,
        "passed": [r["label"] for r in rows if r["gate"]["pass"]],
        "failed": [r["label"] for r in rows if not r["gate"]["pass"]],
    }
    path = RESULTS_DIR / "extension_sweep_summary.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)

    print("\n" + "=" * 60)
    print("SWEEP SUMMARY (crisis 2020-2023)")
    print("=" * 60)
    print(f"{'Target':<10} {'Pass':<6} {'VaMCP':>8} {'Fan':>8} {'ACI':>8} {'EnbPI':>8} {'Wink':>8}")
    for r in rows:
        g = r["gate"]
        print(
            f"{r['label']:<10} {str(g['pass']):<6} "
            f"{g['crisis_vamcp_miscov_pp']:>7.2f}pp "
            f"{g['crisis_native_fan_miscov_pp']:>7.2f}pp "
            f"{g['crisis_aci_winkler']:>8.1f} "
            f"{g['crisis_enbpi_winkler']:>8.1f} "
            f"{g['crisis_vamcp_winkler']:>8.1f}"
        )
    if gdp_row:
        g = gdp_row["gate"]
        print(
            f"{'GDP':<10} {str(g['pass']):<6} "
            f"{g['crisis_vamcp_miscov_pp']:>7.2f}pp "
            f"{g['crisis_native_fan_miscov_pp']:>7.2f}pp "
            f"{g['crisis_aci_winkler']:>8.1f} "
            f"{g['crisis_enbpi_winkler']:>8.1f} "
            f"{g['crisis_vamcp_winkler']:>8.1f}"
        )
    print(f"\nPASSED: {summary['passed']}")
    print(f"FAILED: {summary['failed']}")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
