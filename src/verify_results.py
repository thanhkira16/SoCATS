"""Check the benchmark's MAE and Brier scores from weekly error sums."""
import csv
from collections import defaultdict
from math import isclose
from pathlib import Path

out = Path(__file__).resolve().parents[1] / "results"
columns = {
    "Persistence": ("mae", "persistence_abs_error"),
    "HistGBoost": ("mae", "histgboost_abs_error"),
    "Logistic": ("brier", "logistic_sq_error"),
    "Chart prevalence": ("brier", "prevalence_sq_error"),
}
weekly = defaultdict(list)
with (out/"benchmark_weekly.csv").open(newline="") as stream:
    for row in csv.DictReader(stream):
        weekly[row["level"], row["split"]].append(row)
with (out/"benchmark_metrics.csv").open(newline="") as stream:
    checked = 0
    for row in csv.DictReader(stream):
        if row["model"] not in columns:
            continue
        metric, column = columns[row["model"]]
        block = weekly[row["level"], row["split"]]
        n = sum(int(w["n"]) for w in block)
        value = sum(float(w[column]) for w in block)/n
        assert n == int(row["n"]) and isclose(value, float(row[metric]), abs_tol=1e-10), row
        checked += 1
assert checked == 64
print(f"Verified {checked} aggregate scores across two levels and eight evaluation periods.")
