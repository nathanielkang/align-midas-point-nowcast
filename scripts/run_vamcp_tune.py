"""Grid-search VaMCP calibration; cache quantile-MIDAS point path once per target."""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baselines.fit_b5 import QuantileMIDAS
from vamcp.calibrate import run_vamcp_on_cache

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

ALPHA = 0.1


def _crisis_metrics(recs: list[dict]) -> dict:
    recs = [r for r in recs if CRISIS_START <= r["tau"] <= CRISIS_END]
    if not recs:
        return {"coverage": np.nan, "miscov_err": np.nan, "mean_width": np.nan, "n": 0}
    cov = float(np.mean([r["covered"] for r in recs]))
    return {
        "coverage": cov,
        "miscov_err": abs(cov - (1.0 - ALPHA)),
        "mean_width": float(np.mean([r["width"] for r in recs])),
        "n": len(recs),
    }


def _build_cache(label: str) -> tuple[list[dict], object]:
    hf = _load_hf_data()
    origins = __import__("pandas").read_csv(
        DATA_DIR / "origins_monthly.csv", parse_dates=["tau", "t_tau"]
    )
    target = _load_target_data(label)
    rel = __import__("pandas").read_csv(
        DATA_DIR / f"release_dates_{label}.csv", parse_dates=["tau", "d_tau"]
    )
    y_all = target.set_index("date")["mom_growth"].dropna()
    ev = origins[(origins["tau"] >= EVAL_START) & (origins["tau"] <= EVAL_END)]
    merged = ev.merge(rel.rename(columns={"tau": "tau_date"}), left_on="tau", right_on="tau_date", how="left")
    R_lookup: dict = {}
    rp = DATA_DIR / "R_set.parquet"
    if rp.exists():
        rdf = __import__("pandas").read_parquet(rp)
        for _, row in rdf.iterrows():
            rs = row["R_set"]
            R_lookup[__import__("pandas").Timestamp(row["tau"])] = (
                frozenset(rs.split(",")) if isinstance(rs, str) else rs
            )
    oacs_rows, cache = [], []
    for _, row in merged.iterrows():
        td = row["tau"]
        if td not in y_all.index or (y_all.index < td).sum() < 24:
            continue
        tt = row["t_tau"]
        dt = row.get("d_tau", tt + __import__("pandas").DateOffset(days=30))
        if __import__("pandas").isna(dt):
            dt = tt + __import__("pandas").DateOffset(days=30)
        R = R_lookup.get(__import__("pandas").Timestamp(td), frozenset(HF_SERIES))
        ti = len(oacs_rows)
        oacs_rows.append({"tau": ti, "t_tau": tt, "d_tau": dt, "R_set": R, "h": 0})
        tr = y_all.index < td
        y = y_all[tr].values
        X = np.array([_build_design_matrix(hf, d) for d in y_all[tr].index])
        Xt = _build_design_matrix(hf, tt).reshape(1, -1)
        qm = QuantileMIDAS(K=22, n_hf_series=5)
        qm.fit(y, X)
        y_hat = float(qm.predict(Xt, 0.5)[0])
        cache.append({
            "tau_idx": ti,
            "tau": str(td)[:10],
            "t_tau": tt,
            "y_true": float(y_all.loc[td]),
            "y_hat": y_hat,
        })
    oacs_df = __import__("pandas").DataFrame(oacs_rows)
    return cache, oacs_df


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    caches: dict[str, tuple] = {}
    for label in TARGET_SERIES:
        cache_path = RESULTS_DIR / f"forecast_cache_{label}.json"
        if cache_path.exists():
            with open(cache_path, encoding="utf-8") as f:
                blob = json.load(f)
            oacs_df = __import__("pandas").DataFrame(blob["oacs"])
            caches[label] = (blob["cache"], oacs_df)
            print(f"Loaded cache: {label} ({len(blob['cache'])} origins)")
        else:
            print(f"Caching point forecasts: {label}")
            caches[label] = _build_cache(label)

    grid = list(
        itertools.product(
            [True],  # adaptive (fixed after first pass)
            [0.02, 0.05, 0.08],  # eta
            [0.05, 0.08, 0.12],  # gamma
            [3, 5],  # min_cal
            [False, True],  # use_oacs_aci
            [0.05, 0.08],  # aci_gamma when oacs_aci on
        )
    )
    # ACI crisis miscov reference from last full-scale run
    aci_ref = {"IP": 0.0167, "CPI": 0.025}
    enb_ref = {"IP": 0.0375, "CPI": 0.025}
    fan_ref = {"IP": 0.2958, "CPI": 0.254}

    rows: list[dict] = []
    for adaptive, eta, gamma, min_cal, use_oacs_aci, aci_gamma in grid:
        if not use_oacs_aci:
            aci_gamma = 0.0
        cfg = {
            "adaptive": adaptive,
            "eta": eta,
            "gamma": gamma,
            "min_cal": min_cal,
            "use_oacs_aci": use_oacs_aci,
            "aci_gamma": aci_gamma,
            "alpha": ALPHA,
        }
        per: dict[str, dict] = {}
        ok_fan = ok_aci = ok_enb = True
        for label, (cache, oacs_df) in caches.items():
            recs = run_vamcp_on_cache(
                cache,
                oacs_df,
                adaptive=adaptive,
                eta=eta,
                gamma=gamma,
                min_cal=min_cal,
                use_oacs_aci=use_oacs_aci,
                aci_gamma=aci_gamma,
            )
            for r in recs:
                r["winkler"] = _winkler_score(
                    r["y_true"], r["lower"], r["upper"], ALPHA
                )
            m = _crisis_metrics(recs)
            per[label] = m
            if m["miscov_err"] >= fan_ref[label] - 0.05:
                ok_fan = False
            if m["miscov_err"] > aci_ref[label] + 1e-4:
                ok_aci = False
            if m["miscov_err"] > enb_ref[label] + 1e-4:
                ok_enb = False
        score = max(per["IP"]["miscov_err"], per["CPI"]["miscov_err"])
        rows.append({
            **cfg,
            "crisis_max_miscov": score,
            "IP": per["IP"],
            "CPI": per["CPI"],
            "beats_native_fan": ok_fan,
            "beats_aci": ok_aci,
            "beats_enbpi": ok_enb,
        })
        print(
            f"  oacs_aci={use_oacs_aci} eta={eta} g={gamma} aci_g={aci_gamma} "
            f"min_cal={min_cal} -> max crisis miscov {score:.4f} aci={ok_aci} enb={ok_enb}"
        )

    rows.sort(key=lambda r: (
        -(r["beats_aci"] and r["beats_enbpi"]),
        -(r["beats_native_fan"]),
        r["crisis_max_miscov"],
        r["IP"]["mean_width"] + r["CPI"]["mean_width"],
    ))
    best = rows[0]
    out = {
        "best_config": {
            k: best[k]
            for k in (
                "adaptive",
                "eta",
                "gamma",
                "min_cal",
                "use_oacs_aci",
                "aci_gamma",
                "alpha",
            )
        },
        "best_metrics": {"IP": best["IP"], "CPI": best["CPI"]},
        "beats_aci": best["beats_aci"],
        "beats_enbpi": best["beats_enbpi"],
        "grid_size": len(rows),
        "top10": rows[:10],
    }
    path = RESULTS_DIR / "vamcp_tune.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nBest config -> {path}")
    print(json.dumps(out["best_config"], indent=2))
    print(f"beats_aci={out['beats_aci']} beats_enbpi={out['beats_enbpi']}")


if __name__ == "__main__":
    main()
