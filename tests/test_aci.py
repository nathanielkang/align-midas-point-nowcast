"""Tests for ACI baseline."""

from baselines.aci_conformal import AdaptiveConformalInference


def test_aci_interval_contains_after_wide_calibration() -> None:
    aci = AdaptiveConformalInference(alpha=0.1, gamma=0.1, initial_q=2.0)
    for i in range(30):
        y_hat = 0.0
        y = 0.5 if i % 3 == 0 else 0.0
        lo, hi = aci.get_interval(y_hat)
        aci.update(y, y_hat)
    lo, hi = aci.get_interval(0.0)
    assert hi - lo > 0.5
