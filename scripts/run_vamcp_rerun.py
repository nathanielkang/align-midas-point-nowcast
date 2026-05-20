"""Re-run VaMCP only (tuned config) and merge into full_scale results."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vamcp.calibrate import run_vamcp_on_cache
from vamcp.config_loader import load_vamcp_config

from run_full_scale import _metrics
from run_pilot import RESULTS_DIR, TARGET_SERIES, _winkler_score

ALPHA = 0.1


def main() -> None:
    for label in TARGET_SERIES:
        cfg = load_vamcp_config(label)
        cache_path = RESULTS_DIR / f"forecast_cache_{label}.json"
        with open(cache_path, encoding="utf-8") as f:
            blob = json.load(f)
        oacs_df = pd.DataFrame(blob["oacs"])
        recs = run_vamcp_on_cache(
            blob["cache"],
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
                "tau": r["tau"],
                "y_true": r["y_true"],
                "y_hat": r["y_hat"],
                "lower": r["lower"],
                "upper": r["upper"],
                "covered": r["covered"],
                "width": r["width"],
                "winkler": _winkler_score(
                    r["y_true"], r["lower"], r["upper"], ALPHA
                ),
            })

        fs_path = RESULTS_DIR / f"full_scale_{label}.json"
        with open(fs_path, encoding="utf-8") as f:
            data = json.load(f)
        if "intervals" not in data:
            data["intervals"] = {}
        data["intervals"]["vamcp"] = {
            "full": _metrics(tracks, "full"),
            "crisis": _metrics(tracks, "crisis"),
        }
        data["protocol"]["vamcp_config"] = cfg
        # drop legacy misleading name if present
        data["intervals"].pop("vamcp_quantile_midas", None)
        with open(fs_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        c = data["intervals"]["vamcp"]["crisis"]
        print(
            f"{label} VaMCP crisis: miscov={c['miscov_err']:.4f} "
            f"cov={c['coverage']:.3f} winkler={c['winkler']:.1f}"
        )

    # rebuild summary
    summary = {}
    for label in TARGET_SERIES:
        with open(RESULTS_DIR / f"full_scale_{label}.json", encoding="utf-8") as f:
            summary[label] = json.load(f)
    with open(RESULTS_DIR / "full_scale_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Updated full_scale_summary.json")


if __name__ == "__main__":
    main()
