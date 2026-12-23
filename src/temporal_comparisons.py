"""Evaluate a chart-and-score exit baseline and paired weekly MAE uncertainty."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def score_intervals(weeks):
    rows = []
    for level, frame in weeks[weeks.split.eq("test")].groupby("level"):
        frame = frame.sort_values("target_week")
        dates = pd.to_datetime(frame.target_week)
        assert dates.diff().dropna().eq(pd.Timedelta(days=7)).all()
        totals = frame[["histgboost_abs_error", "persistence_abs_error", "n"]].to_numpy()
        n = len(totals)
        for length in [2, 3, 4]:
            rng = np.random.default_rng(42)
            starts = rng.integers(n, size=(10000, (n + length - 1) // length))
            idx = ((starts[..., None] + np.arange(length)) % n).reshape(10000, -1)[:, :n]
            boot = totals[idx].sum(axis=1)
            models = boot[:, :2] / boot[:, 2, None]
            point = totals.sum(axis=0)
            estimates = point[:2] / point[2]
            for label, value, draws in zip(
                ["HistGBoost", "Persistence", "HistGBoost minus persistence"],
                [*estimates, estimates[0] - estimates[1]],
                [models[:, 0], models[:, 1], models[:, 0] - models[:, 1]]
            ):
                low, high = np.quantile(draws, [.025, .975])
                rows.append((level, length, label, value, low, high))
    return pd.DataFrame(rows, columns=["level","block_weeks","estimate","mae","lower","upper"])


def exit_baseline(panel, level, periods):
    rows = []
    for split in periods:
        if split in ("test", "followup", "validation"):
            training = panel.split.eq("train")
            testing = panel.split.eq(split)
        else:
            end = (pd.Timestamp(split) + pd.Timedelta(weeks=12)).date().isoformat()
            training = panel.target_week.lt(split)
            testing = panel.target_week.between(split, end)
        assert panel.loc[training,"target_week"].max() < panel.loc[testing,"target_week"].min()
        charts = pd.get_dummies(panel.chart, dtype=float)
        train_columns = charts.columns[charts.loc[training].any()]
        design = charts[train_columns].assign(current_score=panel.score_lag_0)
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000))
        model.fit(design.loc[training], panel.loc[training,"y_exit"])
        prob = model.predict_proba(design.loc[testing])[:,1]
        y = panel.loc[testing,"y_exit"]
        rows.append((level, split, len(y), brier_score_loss(y,prob), average_precision_score(y,prob)))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("weekly", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    weeks = pd.read_csv(args.weekly)
    rows = []
    for level, name in [("Song","level1_songs"),("Artist","level2_credits")]:
        panel = pd.read_csv(args.inputs / (name+".csv"))
        rows.extend(exit_baseline(panel, level, weeks.split.unique()))
    baseline = pd.DataFrame(rows, columns=["level","split","n","brier","ap"])
    for name, result in [("mae_intervals",score_intervals(weeks)), ("exit_chart_score",baseline)]:
        path = args.output / (name+".csv")
        if args.verify:
            pd.testing.assert_frame_equal(result, pd.read_csv(path), rtol=1e-8, atol=1e-10)
        else:
            result.to_csv(path, index=False)
