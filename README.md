# Align-MIDAS — reference implementation

**Align-MIDAS** is a release-aligned mixed-frequency point nowcasting pipeline. At each forecast origin, high-frequency regressors are built from the set of series actually observable by that date; unavailable blocks are structurally masked rather than zero-filled. The repository fits several vintage-feasible point engines (sparse penalized MIDAS, aligned Almon MIDAS, release-aligned reservoir readouts, and optional convex blends) and selects hyperparameters on a pre-crisis tuning window only.

This repository is a **code supplement only**. It does **not** include manuscript sources, figure assets, precomputed leaderboard tables, or frozen result JSON from paper runs.

## Requirements

- Python 3.10+
- `pip install -r requirements.txt`
- [FRED API key](https://fred.stlouisfed.org/docs/api/api_key.html) for full vintage-aware data build

## Quick check (no API)

```bash
python scripts/smoke_test.py
python -m pytest tests/ -q
```

## Reproduce locally

**1. Build panels** (once per machine):

```bash
export FRED_API_KEY=your_key
python scripts/run_pilot.py --step P1 --api-key "$FRED_API_KEY"
```

**2. Protocol audit** (release calendar vs legacy design matrix):

```bash
python scripts/audit_hf_missing.py IP
```

**3. Point-engine search** (writes summaries under `results/` locally; not in git):

```bash
python scripts/run_align_midas_sweep.py --targets IP CPI
python scripts/run_align_midas_mega_sweep.py --targets IP CPI
```

**4. Legacy competitor baseline** (same pseudo real-time protocol):

```bash
python scripts/run_full_scale.py
python scripts/run_full_scale.py --skip-slow
```

Tune-window selection uses **2010–2019** only; holdout evaluation for **2020–2023** must not be used to pick models. Store chosen hyperparameters in a local `config/align_midas_best.json` (gitignored).

## Layout

```
├── baselines/       # MIDAS point engines + Align-MIDAS variants
├── config/          # Example YAML templates (no frozen paper numbers in git)
├── data/            # Generated locally (see data/README.md)
├── scripts/         # Data build, audits, training/evaluation drivers
├── tests/
├── vamcp/           # Shared vintage utilities from companion interval codebase
└── requirements.txt
```

## Method (short)

For month \(\tau\), forecast origin \(t_\tau\) uses information \(\mathcal{F}_{t_\tau}\) and release-aligned predictor index set \(\mathcal{R}(t_\tau)\). Align-MIDAS forms a masked high-frequency design matrix, refits at each origin, and outputs a point nowcast scored against first-release outcomes when they publish.

## Citation

If you use this code, cite the accompanying journal article when available.

## License

MIT License. See `LICENSE`.
