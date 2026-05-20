"""OACS on/off ablation with tuned config/vamcp.yaml on cached point forecasts."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vamcp.calibrate import run_vamcp_on_cache
from vamcp.config_loader import load_vamcp_config

from run_full_scale import _metrics
from run_pilot import HF_SERIES, RESULTS_DIR, TARGET_SERIES, _winkler_score

ALPHA = 0.1
FULL_SCHEMA = frozenset(HF_SERIES)


def _load_cache(label: str) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    path = RESULTS_DIR / f"forecast_cache_{label}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}; run scripts/cache_forecasts.py first."
        )
    with open(path, encoding="utf-8") as f:
        blob = json.load(f)
    return blob["cache"], pd.DataFrame(blob["oacs"])


def _oacs_df_for_mode(oacs_df: pd.DataFrame, use_oacs_schema: bool) -> pd.DataFrame:
    """OACS-off: uniform full HF schema (pilot P3c), disabling schema filtering."""
    if use_oacs_schema:
        return oacs_df.copy()
    df = oacs_df.copy()
    df["R_set"] = [FULL_SCHEMA] * len(df)
    return df


def _run_mode(
    cache: list[dict[str, Any]],
    oacs_df: pd.DataFrame,
    cfg: dict[str, Any],
) -> dict[str, dict[str, float]]:
    recs = run_vamcp_on_cache(
        cache,
        oacs_df,
        alpha=cfg["alpha"],
        adaptive=cfg["adaptive"],
        eta=cfg["eta"],
        gamma=cfg["gamma"],
        min_cal=cfg["min_cal"],
        use_oacs_aci=cfg["use_oacs_aci"],
        aci_gamma=cfg["aci_gamma"],
        use_oacs_enbpi=cfg.get("use_oacs_enbpi", False),
        inflate_coef=cfg.get("inflate_coef", 1.0),
    )
    tracks = []
    for r in recs:
        tracks.append({
            "tau": r["tau"][:10] if isinstance(r["tau"], str) else str(r["tau"])[:10],
            "covered": r["covered"],
            "width": r["width"],
            "winkler": _winkler_score(r["y_true"], r["lower"], r["upper"], ALPHA),
        })
    return {
        "full": _metrics(tracks, "full"),
        "crisis": _metrics(tracks, "crisis"),
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for label in TARGET_SERIES:
        cfg = load_vamcp_config(label)
        cache, oacs_df = _load_cache(label)
        out = {
            "protocol": {
                "vamcp_config": cfg,
                "ablation": "OACS schema filter on vs off (tuned hyperparameters frozen)",
            },
            "oacs_on": _run_mode(cache, _oacs_df_for_mode(oacs_df, True), cfg),
            "oacs_off": _run_mode(cache, _oacs_df_for_mode(oacs_df, False), cfg),
        }
        path = RESULTS_DIR / f"oacs_ablation_{label}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        on_c = out["oacs_on"]["crisis"]
        off_c = out["oacs_off"]["crisis"]
        print(
            f"{label} crisis OACS-on:  cov={on_c['coverage']:.4f} "
            f"miscov={on_c['miscov_err']*100:.2f}pp winkler={on_c['winkler']:.1f}"
        )
        print(
            f"{label} crisis OACS-off: cov={off_c['coverage']:.4f} "
            f"miscov={off_c['miscov_err']*100:.2f}pp winkler={off_c['winkler']:.1f}"
        )
        print(f"  wrote {path}")


if __name__ == "__main__":
    main()
