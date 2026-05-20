"""Load per-target VaMCP hyperparameters from config/vamcp.yaml."""

from __future__ import annotations

from pathlib import Path

import yaml

def vamcp_config_path() -> Path:
    root = Path(__file__).resolve().parents[1]
    for base in (root, root.parent):
        path = base / "config" / "vamcp.yaml"
        if path.is_file():
            return path
    raise FileNotFoundError("config/vamcp.yaml not found under code root or parent pack")


_CFG = vamcp_config_path()


def load_vamcp_config(target: str) -> dict:
    with open(_CFG, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    base = {
        "alpha": raw["alpha"],
        "adaptive": raw.get("adaptive", True),
        "use_oacs_aci": raw.get("use_oacs_aci", True),
        "use_oacs_enbpi": raw.get("use_oacs_enbpi", False),
        "min_cal": raw.get("min_cal", 3),
        "inflate_coef": raw.get("inflate_coef", 1.0),
        "fusion_mode": raw.get("fusion_mode", "union"),
    }
    spec = raw[target]
    return {**base, **spec}
