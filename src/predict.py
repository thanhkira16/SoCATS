"""Apply the published main-partition score and exit models to prepared panel rows."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

MODELS = Path(__file__).resolve().parents[1] / "models"


def predict(frame, level):
    weights = json.loads((MODELS / (level + ".json")).read_text())
    charts = weights["charts"]
    if not frame.chart.isin(charts).all():
        raise ValueError("Unrecognized or missing chart")
    history = frame[weights["lags"]].to_numpy(dtype=float)
    if not np.isfinite(history).all():
        raise ValueError("Four finite weekly scores are required")
    indicators = frame.chart.to_numpy()[:, None] == np.array(charts)
    visual = frame[weights["visual"]].to_numpy(dtype=float, copy=True)
    for col in weights.get("log1p", []):
        index = weights["visual"].index(col)
        if (visual[:, index] < 0).any():
            raise ValueError("Channel counts must be nonnegative")
        visual[:, index] = np.log1p(visual[:, index])
    if np.isinf(visual).any():
        raise ValueError("Use missing values for unobserved descriptors")
    visual = np.where(np.isnan(visual), weights["medians"], visual)
    x = np.column_stack([history, indicators, visual])
    reg = weights["score"]
    score = np.full(len(frame), reg["intercept"])
    for tree in reg["trees"]:
        nodes = np.zeros(len(frame), dtype=int)
        features, thresholds, left, right, values = map(np.asarray, tree)
        active = np.flatnonzero(features[nodes] >= 0)
        while active.size:
            n = nodes[active]
            nodes[active] = np.where(x[active, features[n]] <= thresholds[n], left[n], right[n])
            active = active[features[nodes[active]] >= 0]
        score += values[nodes]
    clf = weights["exit"]
    prob = expit(((x - clf["mean"]) / clf["scale"]) @ clf["coef"] + clf["intercept"])
    return pd.DataFrame({"next_week_score": np.maximum(score, 0), "exit_probability": prob}, index=frame.index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("level", choices=["song", "artist", "artist_hc", "artist_htc"] + sorted(p.stem for pattern in ("spotify_*.json", "video_*.json") for p in MODELS.glob(pattern)))
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("output_csv", type=Path)
    args = parser.parse_args()
    predict(pd.read_csv(args.input_csv), args.level).to_csv(args.output_csv, index=False)
