"""Fetch VaMCP pilot data without a FRED API key.

Sources
-------
- **IP first-release vintages:** Philadelphia Fed Real-Time Data Set (iptMvMd.xlsx)
- **HF daily predictors:** FRED public CSV export (latest vintage; minor revision risk)
- **CPI first-release:** not available here without FRED API or a one-time ALFRED zip;
  use ``run_pilot.py --step P1 --api-key ...`` for CPIAUCSL, or drop
  ``first_releases_CPI.csv`` from a manual ALFRED "Initial Release Only" download.
"""

from __future__ import annotations

import re
import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from fetch_fred_vintages import build_observable_sets, compute_monthly_origins

DATA_DIR = Path(__file__).resolve().parent
RAW_DIR = DATA_DIR / "raw"

PHILLY_IP_URL = (
    "https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/"
    "real-time-data/data-files/xlsx/iptMvMd.xlsx"
)
PHILLY_PCPI_URL = (
    "https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/"
    "real-time-data/data-files/xlsx/pcpiMvMd.xlsx"
)

HF_SERIES = ["DGS10", "BAAFFM", "VIXCLS", "DCOILWTICO", "ICSA"]
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"

_VINTAGE_RE = re.compile(r"^[A-Z]+(\d{2})M(\d{1,2})$")


def _parse_philly_period(s: str) -> pd.Timestamp:
    s = str(s).strip()
    if ":" in s:
        y, m = s.split(":", 1)
        return pd.Timestamp(year=int(y), month=int(m), day=1)
    return pd.to_datetime(s)


def _parse_philly_vintage_col(col: str) -> pd.Timestamp:
    """e.g. IPT62M11 -> 1962-11-01 (vintage month)."""
    m = _VINTAGE_RE.match(col)
    if not m:
        raise ValueError(f"Unrecognized vintage column name: {col}")
    yy, mm = int(m.group(1)), int(m.group(2))
    year = 1900 + yy if yy >= 30 else 2000 + yy
    return pd.Timestamp(year=year, month=mm, day=1)


def parse_philly_first_releases(
    xlsx_path: Path,
    eval_start: str,
    eval_end: str,
) -> pd.DataFrame:
    """Extract first-release level and release date from a Philly Fed vintage matrix."""
    df = pd.read_excel(xlsx_path, sheet_name=0, header=0)
    period_col = df.columns[0]
    df = df.rename(columns={period_col: "period"})
    vintage_cols = [c for c in df.columns if c != "period"]

    start_ts, end_ts = pd.Timestamp(eval_start), pd.Timestamp(eval_end)
    records: list[dict] = []

    for _, row in df.iterrows():
        try:
            tau = _parse_philly_period(row["period"])
        except Exception:
            continue
        if tau < start_ts or tau > end_ts:
            continue
        first_val, first_vintage = None, None
        for col in vintage_cols:
            val = row[col]
            if pd.notna(val):
                first_val = float(val)
                first_vintage = _parse_philly_vintage_col(str(col))
                break
        if first_val is None:
            continue
        records.append(
            {
                "date": tau,
                "first_release_value": first_val,
                "release_date": first_vintage,
            }
        )

    out = pd.DataFrame(records)
    if out.empty:
        return out
    return out.sort_values("date").reset_index(drop=True)


def download_fred_csv(series_id: str, dest: Path) -> pd.Series:
    """Download latest-vintage daily/monthly series via public FRED graph CSV."""
    url = FRED_CSV_URL.format(series_id=series_id)
    urllib.request.urlretrieve(url, dest)
    df = pd.read_csv(dest)
    date_col = df.columns[0]
    val_col = df.columns[1]
    s = pd.to_numeric(df[val_col], errors="coerce")
    s.index = pd.to_datetime(df[date_col])
    s = s.dropna()
    s.name = series_id
    return s


def download_raw(philly_ip: bool = True, hf: bool = True) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if philly_ip:
        dest = RAW_DIR / "iptMvMd.xlsx"
        if not dest.exists():
            print(f"  Downloading Philly Fed IP vintages -> {dest.name}")
            urllib.request.urlretrieve(PHILLY_IP_URL, dest)
    if hf:
        for sid in HF_SERIES:
            dest = RAW_DIR / f"fred_{sid}.csv"
            if not dest.exists():
                print(f"  Downloading FRED CSV {sid} -> {dest.name}")
                download_fred_csv(sid, dest)


def run_p1_public(
    eval_start: str = "2010-01-01",
    eval_end: str = "2023-12-01",
    train_start: str = "1990-01-01",
    hf_series: Optional[list[str]] = None,
) -> dict[str, Path]:
    """Build P1 artifacts without FRED API (IP + HF complete; CPI target optional)."""
    hf_series = hf_series or HF_SERIES
    download_raw()

    origins = compute_monthly_origins(eval_start, eval_end)
    origins.to_csv(DATA_DIR / "origins_monthly.csv", index=False)

    ip_fr = parse_philly_first_releases(
        RAW_DIR / "iptMvMd.xlsx",
        train_start,
        eval_end,
    )
    ip_fr.to_csv(DATA_DIR / "first_releases_IP.csv", index=False)

    ip_rel = ip_fr[["date", "release_date"]].rename(
        columns={"date": "tau", "release_date": "d_tau"}
    )
    ip_rel.to_csv(DATA_DIR / "release_dates_IP.csv", index=False)

    hf_data: dict[str, pd.Series] = {}
    for sid in hf_series:
        csv_path = RAW_DIR / f"fred_{sid}.csv"
        if not csv_path.exists():
            download_fred_csv(sid, csv_path)
        hf_data[sid] = download_fred_csv(sid, csv_path)
        hf_data[sid].to_csv(DATA_DIR / f"hf_{sid}.csv", header=True)

    R_sets = build_observable_sets_from_series(hf_data, origins)
    R_sets_out = R_sets.copy()
    R_sets_out["R_set"] = R_sets_out["R_set"].apply(
        lambda s: ",".join(sorted(s)) if isinstance(s, frozenset) else s
    )
    R_sets_out.to_parquet(DATA_DIR / "R_set.parquet", index=False)

    written = {
        "origins": DATA_DIR / "origins_monthly.csv",
        "first_releases_IP": DATA_DIR / "first_releases_IP.csv",
        "release_dates_IP": DATA_DIR / "release_dates_IP.csv",
        "R_set": DATA_DIR / "R_set.parquet",
    }
    cpi_path = DATA_DIR / "first_releases_CPI.csv"
    if not cpi_path.exists():
        print(
            "\n[WARN] first_releases_CPI.csv missing - CPI needs FRED API or manual ALFRED zip.\n"
            "  Option A: python scripts/run_pilot.py --step P1 --api-key YOUR_KEY\n"
            "  Option B: ALFRED -> CPIAUCSL -> Initial Release Only -> tab zip -> parse\n"
        )
    else:
        written["first_releases_CPI"] = cpi_path

    return written


def build_observable_sets_from_series(
    hf_data: dict[str, pd.Series],
    origins: pd.DataFrame,
) -> pd.DataFrame:
    """Same logic as build_observable_sets but from in-memory series (no API)."""
    records: list[dict] = []
    for _, row in origins.iterrows():
        t_tau = row["t_tau"]
        available = frozenset(
            sid for sid, s in hf_data.items() if (s.index <= t_tau).any()
        )
        records.append({"tau": row["tau"], "t_tau": t_tau, "R_set": available})
    return pd.DataFrame(records)


if __name__ == "__main__":
    paths = run_p1_public()
    print("Wrote:")
    for k, p in paths.items():
        print(f"  {k}: {p}")
