"""Quick sanity check on synthetic data — should run in <30 seconds on CPU."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baselines.fit_u_midas import UMIDAS
from vamcp.oacs import OACSFilter
from vamcp.online_conformal import OnlineConformal
from vamcp.wrapper import VaMCPWrapper


def _generate_synthetic_data(
    n_months: int = 60,
    n_hf: int = 5,
    K: int = 22,
    regime_break: int = 40,
    seed: int = 42,
) -> dict:
    rng = np.random.RandomState(seed)

    y = np.concatenate([
        rng.normal(0.3, 0.5, regime_break),
        rng.normal(-0.8, 1.5, n_months - regime_break),
    ])

    X = np.zeros((n_months, K * n_hf))
    for tau in range(n_months):
        for j in range(n_hf):
            signal = y[tau] * (0.3 + 0.1 * j)
            noise = rng.normal(0, 0.5, K)
            X[tau, j * K : (j + 1) * K] = signal + noise

    base_date = pd.Timestamp("2019-01-01")
    origins = []
    for i in range(n_months):
        target_month = base_date + pd.DateOffset(months=i)
        t_tau = target_month - pd.tseries.offsets.BusinessDay(1)
        while t_tau.month == target_month.month:
            t_tau -= pd.tseries.offsets.BusinessDay(1)

        delay = rng.randint(15, 46)
        d_tau = target_month + pd.DateOffset(days=delay)

        if rng.rand() < 0.15:
            drop_j = rng.randint(0, n_hf)
            R_set = frozenset(range(n_hf)) - {drop_j}
        else:
            R_set = frozenset(range(n_hf))

        origins.append({
            "tau": i,
            "t_tau": t_tau,
            "d_tau": d_tau,
            "R_set": R_set,
            "h": 0,
        })

    origins_df = pd.DataFrame(origins)
    return {"y": y, "X": X, "origins_df": origins_df}


def _check_lemma1(
    pool_snapshots: dict[int, list[int]],
    origins_df: pd.DataFrame,
) -> bool:
    """Verify that at each issuance, every pool member had d_k <= t_tau."""
    for tau, pool_members in pool_snapshots.items():
        row = origins_df.loc[origins_df["tau"] == tau].iloc[0]
        t_tau = row["t_tau"]
        for k in pool_members:
            k_row = origins_df.loc[origins_df["tau"] == k].iloc[0]
            if k_row["d_tau"] > t_tau:
                return False
    return True


def _bootstrap_online_state(
    y: np.ndarray,
    X: np.ndarray,
    n_boot: int,
    alpha: float,
) -> tuple[float, float]:
    """Compute initial q_lower/q_upper from training-set leave-one-out residuals."""
    model = UMIDAS(K=22, n_hf_series=5)
    residuals: list[float] = []
    for i in range(max(12, n_boot), len(y)):
        model.fit(y[:i], X[:i])
        pred = float(model.predict(X[i : i + 1])[0])
        residuals.append(y[i] - pred)
    if len(residuals) < 3:
        return -1.0, 1.0
    arr = np.array(residuals)
    return float(np.quantile(arr, alpha / 2)), float(np.quantile(arr, 1 - alpha / 2))


def main() -> int:
    print("=" * 60)
    print("VaMCP Smoke Test (synthetic data)")
    print("=" * 60)

    data = _generate_synthetic_data()
    y, X, origins_df = data["y"], data["X"], data["origins_df"]
    n_months = len(y)
    eval_start = n_months - 24

    alpha = 0.1
    eta = 0.02
    q_low_init, q_up_init = _bootstrap_online_state(
        y[:eval_start], X[:eval_start], n_boot=12, alpha=alpha
    )

    model = UMIDAS(K=22, n_hf_series=5)
    oacs_filter = OACSFilter(origins_df)
    online_conf = OnlineConformal(alpha=alpha, eta=eta)
    online_conf.set_state({
        "q_lower": q_low_init,
        "q_upper": q_up_init,
        "alpha": alpha,
        "eta": eta,
    })

    wrapper = VaMCPWrapper(
        base_forecaster=model,
        oacs_filter=oacs_filter,
        online_conformal=online_conf,
        mode="online",
    )

    warmup_start = 12
    for tau_idx in range(warmup_start, eval_start):
        model.fit(y[:tau_idx], X[:tau_idx])
        y_hat = float(model.predict(X[tau_idx : tau_idx + 1])[0])
        row = origins_df.loc[origins_df["tau"] == tau_idx].iloc[0]
        wrapper.issue_interval(tau_idx, row["t_tau"], y_hat, mode="online")
        wrapper.update_on_release(tau_idx, y[tau_idx], y_hat)

    results: list[dict] = []
    pool_snapshots: dict[int, list[int]] = {}

    for tau_idx in range(eval_start, n_months):
        row = origins_df.loc[origins_df["tau"] == tau_idx].iloc[0]
        t_tau = row["t_tau"]

        model.fit(y[:tau_idx], X[:tau_idx])
        y_hat = float(model.predict(X[tau_idx : tau_idx + 1])[0])

        R_tau = row["R_set"]
        pool = oacs_filter.build_pool(tau_idx, t_tau, R_tau, h_tau=0)
        pool_snapshots[tau_idx] = pool

        interval = wrapper.issue_interval(tau_idx, t_tau, y_hat, mode="online")

        covered = interval["lower"] <= y[tau_idx] <= interval["upper"]
        width = interval["upper"] - interval["lower"]

        results.append({
            "tau": tau_idx,
            "y_true": y[tau_idx],
            "y_hat": y_hat,
            "lower": interval["lower"],
            "upper": interval["upper"],
            "width": width,
            "covered": covered,
            "pool_size": interval["pool_size"],
        })

        wrapper.update_on_release(tau_idx, y[tau_idx], y_hat)

    coverage = np.mean([r["covered"] for r in results])
    widths = [r["width"] for r in results]
    mean_width = np.mean(widths)
    all_positive_width = all(w > 0 for w in widths)

    lemma1_pass = _check_lemma1(pool_snapshots, origins_df)
    no_current_in_pool = all(
        tau not in members for tau, members in pool_snapshots.items()
    )

    checks = {
        "Coverage in [0.7, 1.0]": 0.7 <= coverage <= 1.0,
        "All intervals positive width": all_positive_width,
        "Lemma 1 (no future data in pool)": lemma1_pass,
        "Current month excluded from pool": no_current_in_pool,
    }

    print(f"\n{'Metric':<45} {'Value':>10}")
    print("-" * 57)
    print(f"{'Evaluation months':<45} {len(results):>10d}")
    print(f"{'Warmup months':<45} {eval_start - warmup_start:>10d}")
    print(f"{'Init q_lower':<45} {q_low_init:>10.4f}")
    print(f"{'Init q_upper':<45} {q_up_init:>10.4f}")
    print(f"{'Coverage':<45} {coverage:>10.3f}")
    print(f"{'Mean width':<45} {mean_width:>10.4f}")
    print(f"{'Min width':<45} {min(widths):>10.4f}")
    print(f"{'Max width':<45} {max(widths):>10.4f}")

    print(f"\n{'Check':<45} {'Result':>10}")
    print("-" * 57)
    all_pass = True
    for name, passed in checks.items():
        status = "PASS" if passed else "FAIL"
        print(f"{name:<45} {status:>10}")
        if not passed:
            all_pass = False

    print()
    if all_pass:
        print("All checks PASSED.")
        return 0
    else:
        print("Some checks FAILED.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
