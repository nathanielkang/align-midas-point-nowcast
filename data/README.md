# Data

This repository does **not** ship precomputed evaluation panels or result files.

## Obtain inputs

1. Register for a free [FRED API key](https://fred.stlouisfed.org/docs/api/api_key.html).
2. Set `FRED_API_KEY` in your environment.
3. Run the data build step:

```bash
python scripts/run_pilot.py --step P1 --api-key "$FRED_API_KEY"
```

This writes first-release targets, release dates, high-frequency predictors, forecast origins, and OACS observable-set snapshots under `data/`.

For a minimal IP-only fetch without a key, see `data/fetch_public_data.py` (subset of series).

## Expected layout (after P1)

| File | Role |
|------|------|
| `origins_monthly.csv` | Forecast origins \(t_\tau\) |
| `first_releases_{TARGET}.csv` | First-release target levels |
| `release_dates_{TARGET}.csv` | Publication dates \(d_\tau\) |
| `hf_*.csv` | Daily high-frequency predictors |
| `R_set.parquet` | Origin-aligned observable sets |

Targets used in the reference experiments: `IP`, `CPI`, and optional extensions (`RSAFS`, `HOUST`, `UNRATE`).
