"""Check the released metric grid and run every model on synthetic inputs."""
import json
import numpy as np
import pandas as pd
from predict import MODELS, predict

results = pd.read_csv(MODELS.parent / "results/video_comparison.csv")
assert list(results) == ["features", "rows", "mae", "brier", "ap", "level"]
assert len(results) == 30 and not results.duplicated(["level", "features"]).any()
assert results.groupby("level").size().to_dict() == {"artist": 19, "song": 11}
assert results.mae.ge(0).all() and results.brier.between(0, 1).all() and results.ap.between(0, 1).all()
for row in results.itertuples():
    assert row.rows == {"artist": 1917, "song": 2240}[row.level]
    name = ("video_" if row.features.endswith(("+V", "+D")) else "spotify_") + row.level + "_" + row.features.lower().replace("+", "")
    weights = json.loads((MODELS / (name + ".json")).read_text())
    assert ("video_age_days" in weights["visual"]) == row.features.endswith(("+V", "+D"))
    assert ("log_video_views" in weights["visual"]) == row.features.endswith("+V")
    assert set(weights) == {"charts", "lags", "visual", "medians", "score", "exit"}
    assert set(weights["score"]) == {"intercept", "trees"}
    assert set(weights["exit"]) == {"mean", "scale", "coef", "intercept"}
    assert len(weights["score"]["trees"]) == 80
    assert len(weights["medians"]) == len(weights["visual"])
    frame = pd.DataFrame({"chart": weights["charts"]})
    frame[weights["lags"]] = 0.25
    for col in weights["visual"]:
        frame[col] = np.nan
    out = predict(frame, name)
    assert np.isfinite(out.to_numpy()).all() and out.next_week_score.ge(0).all()
    assert out.exit_probability.between(0, 1).all()
print("30 model pairs passed structural and synthetic inference checks.")
