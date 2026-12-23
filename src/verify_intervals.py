"""Recompute paired temporal block intervals from published weekly error sums."""
from pathlib import Path

import pandas as pd

from temporal_comparisons import score_intervals

results = Path(__file__).resolve().parents[1] / "results"
observed = score_intervals(pd.read_csv(results / "benchmark_weekly.csv"))
pd.testing.assert_frame_equal(observed, pd.read_csv(results / "mae_intervals.csv"))
print(f"Verified {len(observed)} bootstrap estimates and their 95% intervals.")
