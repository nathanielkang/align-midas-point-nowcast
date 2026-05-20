from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .coverage import compute_coverage, compute_mean_width, compute_miscoverage_error
from .winkler import compute_winkler_score


class EvaluationRunner:
    """Unified evaluation harness for comparing interval forecasting methods
    against first-release macro outcomes."""

    def __init__(
        self,
        y_true: np.ndarray,
        intervals_dict: dict[str, tuple[np.ndarray, np.ndarray]],
        alpha: float = 0.1,
    ) -> None:
        self.y_true = np.asarray(y_true, dtype=float)
        self.intervals_dict = {
            k: (np.asarray(lo, float), np.asarray(hi, float))
            for k, (lo, hi) in intervals_dict.items()
        }
        self.alpha = alpha

    def _evaluate_method(
        self, y: np.ndarray, lower: np.ndarray, upper: np.ndarray
    ) -> dict[str, float]:
        cov = compute_coverage(y, lower, upper)
        return {
            "coverage": cov,
            "miscoverage_error": compute_miscoverage_error(cov, self.alpha),
            "mean_width": compute_mean_width(lower, upper),
            "winkler_score": compute_winkler_score(y, lower, upper, self.alpha),
        }

    def run_all(self) -> pd.DataFrame:
        """Compute all metrics for every method. Returns a summary DataFrame."""
        rows: list[dict] = []
        for name, (lo, hi) in self.intervals_dict.items():
            metrics = self._evaluate_method(self.y_true, lo, hi)
            metrics["method"] = name
            rows.append(metrics)
        df = pd.DataFrame(rows).set_index("method")
        return df[["coverage", "miscoverage_error", "mean_width", "winkler_score"]]

    def run_subsample(self, mask: np.ndarray) -> pd.DataFrame:
        """Evaluate on a boolean-masked subset of the data."""
        mask = np.asarray(mask, dtype=bool)
        y_sub = self.y_true[mask]
        rows: list[dict] = []
        for name, (lo, hi) in self.intervals_dict.items():
            metrics = self._evaluate_method(y_sub, lo[mask], hi[mask])
            metrics["method"] = name
            rows.append(metrics)
        df = pd.DataFrame(rows).set_index("method")
        return df[["coverage", "miscoverage_error", "mean_width", "winkler_score"]]

    def compare_methods(self, method_a: str, method_b: str) -> dict[str, float]:
        """Pairwise comparison between two methods on all metrics."""
        lo_a, hi_a = self.intervals_dict[method_a]
        lo_b, hi_b = self.intervals_dict[method_b]
        ma = self._evaluate_method(self.y_true, lo_a, hi_a)
        mb = self._evaluate_method(self.y_true, lo_b, hi_b)
        return {
            f"delta_coverage ({method_a} - {method_b})": ma["coverage"] - mb["coverage"],
            f"delta_width ({method_a} - {method_b})": ma["mean_width"] - mb["mean_width"],
            f"delta_winkler ({method_a} - {method_b})": ma["winkler_score"] - mb["winkler_score"],
        }

    def to_latex(self, caption: Optional[str] = None) -> str:
        """Format results as a LaTeX booktabs table."""
        df = self.run_all()
        df_fmt = df.copy()
        df_fmt["coverage"] = df_fmt["coverage"].map(lambda x: f"{x:.3f}")
        df_fmt["miscoverage_error"] = df_fmt["miscoverage_error"].map(lambda x: f"{x:.4f}")
        df_fmt["mean_width"] = df_fmt["mean_width"].map(lambda x: f"{x:.4f}")
        df_fmt["winkler_score"] = df_fmt["winkler_score"].map(lambda x: f"{x:.4f}")

        col_fmt = "l" + "c" * len(df_fmt.columns)
        header = " & ".join(["Method"] + [c.replace("_", " ").title() for c in df_fmt.columns])

        lines = [
            r"\begin{table}[t]",
            r"\centering",
            f"\\begin{{tabular}}{{{col_fmt}}}",
            r"\toprule",
            header + r" \\",
            r"\midrule",
        ]
        for method, row in df_fmt.iterrows():
            lines.append(f"{method} & " + " & ".join(row.values) + r" \\")
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
        if caption:
            lines.append(f"\\caption{{{caption}}}")
        lines.append(r"\end{table}")
        return "\n".join(lines)
