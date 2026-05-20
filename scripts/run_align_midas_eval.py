"""Evaluate frozen Align-MIDAS configs (align_midas_best.json) for manuscript tables."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from run_align_midas_mega_sweep import _predict_stack, _predict_variant
from run_align_midas_sweep import (
    _collect_cases,
    _errors_for_preds,
    _load_target_data,
)

CONFIG_PATH = CODE_ROOT / "config" / "align_midas_best.json"
RESULTS_DIR = CODE_ROOT / "results"
TARGETS = ["IP", "CPI", "RSAFS", "HOUST", "UNRATE"]


def _predict_frozen(cases: list[dict], cfg: dict) -> list[float]:
    v = cfg["variant"]
    if v == "stack_tune":
        stack_bases = cfg.get("stack_bases")
        if stack_bases and isinstance(stack_bases[0], str):
            name_map = {
                "naive": ("naive", {}),
                "align_almon": ("align_almon", {}),
                "align_elastic": (
                    "align_elastic",
                    {"alpha": cfg.get("alpha", 0.005), "l1_ratio": cfg.get("l1_ratio", 0.8)},
                ),
                "align_ridge": ("align_ridge", {"alpha": 10.0, "l1_ratio": 0.0}),
                "align_mfesn": ("align_mfesn", {"n_reservoir": cfg.get("n_reservoir", 120)}),
                "align_ml": ("align_ml", {"alpha": 0.02, "l1_ratio": 0.5}),
            }
            bases = [name_map[s] for s in stack_bases if s in name_map]
        else:
            bases = cfg.get("stack_bases_full") or []
        return _predict_stack(
            cases,
            {
                "variant": "stack_tune",
                "alpha": cfg.get("alpha", 0.1),
                "stack_bases": bases,
            },
        )
    alpha = cfg.get("alpha", 0.01)
    if v in ("align_mfesn", "blend_naive_mfesn") and cfg.get("n_reservoir"):
        alpha = float(cfg["n_reservoir"])
    return _predict_variant(
        cases,
        v,
        alpha,
        cfg.get("l1_ratio", 0.5),
        cfg.get("blend_w", 0.0),
        n_reservoir=int(cfg.get("n_reservoir", 120)),
    )


def main() -> None:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        frozen = json.load(f)

    out: dict = {"protocol": frozen.get("tune_window"), "targets": {}}
    for label in TARGETS:
        try:
            _load_target_data(label)
        except FileNotFoundError:
            print(f"Skip {label}: no first_release file")
            continue
        cfg = frozen["targets"].get(label)
        if cfg is None:
            cfg = frozen["targets"]["IP"]
            print(f"{label}: using IP config fallback")
        cases = _collect_cases(label)
        preds = _predict_frozen(cases, cfg)
        metrics = _errors_for_preds(cases, preds)
        out["targets"][label] = {**cfg, **metrics}
        print(
            f"{label}: crisis={metrics['rmse_crisis']:.4f} "
            f"full={metrics['rmse_full']:.4f} ({cfg['variant']})"
        )

    path = RESULTS_DIR / "align_midas_eval.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
