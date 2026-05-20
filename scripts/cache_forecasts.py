"""Cache quantile-MIDAS point forecasts for fast VaMCP calibration sweeps."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from run_vamcp_tune import _build_cache
from run_pilot import RESULTS_DIR, TARGET_SERIES


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for label in TARGET_SERIES:
        cache, oacs_df = _build_cache(label)
        path = RESULTS_DIR / f"forecast_cache_{label}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "cache": cache,
                    "oacs": oacs_df.to_dict(orient="records"),
                },
                f,
                default=str,
            )
        print(f"Wrote {path} ({len(cache)} origins)")


if __name__ == "__main__":
    main()
