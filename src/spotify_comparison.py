"""Fixed-split comparisons with optional retrospective platform features."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]


from build import identifier, normalized
KEY = ["chart", "origin", "credit_id"]



def spotify(songs, source):
    raw = pd.read_csv(source,
                      keep_default_na=False, low_memory=False)
    raw["song_id"] = [identifier("song", normalized(s), normalized(a))
                      for s, a in zip(raw.song, raw.artist)]
    raw = raw.rename(columns={"region": "chart", "date_from": "origin"})
    keys = ["chart", "origin", "song_id"]
    m = songs[keys + ["split"]].merge(raw, on=keys, how="left", validate="one_to_one")
    active = m.split.isin(["train", "test"])
    assert m.loc[active, "spotify_status"].isna().sum() == 153
    active = active & m.spotify_status.notna()
    assert m.loc[active, "spotify_status"].eq("ok").all()
    for field in ["spotify_collected_at", "spotify_artist_metrics_collected_at"]:
        assert m.loc[active, field].str.startswith("2026-11-21").all()
    assert m.loc[active, "spotify_artist_metrics_status"].eq("ok").all()
    age = (pd.to_datetime(m.origin) - pd.to_datetime(m.spotify_release_date)).dt.days
    x = pd.DataFrame({"age": age.where(age >= 0)})
    for col in ["plays", "primary_artist_monthly_listeners", "primary_artist_followers"]:
        v = pd.to_numeric(m["spotify_" + col])
        assert v[active].ge(0).all()
        x[col] = np.log1p(v)
    print(x.isna().groupby(m.split).sum().to_string())
    return x



def export(model, classifier, base, features, imputer, tag):
    import json
    trees = []
    for step in model._predictors:
        n = step[0].nodes
        trees.append([np.where(n["is_leaf"], -1, n["feature_idx"].astype(int)).tolist(),
                      *[n[k].tolist() for k in ("num_threshold", "left", "right", "value")]])
    scaler, logit = classifier.steps[0][1], classifier.steps[1][1]
    obj = dict(charts=list(base.columns[4:]), lags=list(base.columns[:4]),
               visual=list(features.columns) if features is not None else [],
               medians=imputer.statistics_.tolist() if features is not None else [],
               score=dict(intercept=model._baseline_prediction.item(), trees=trees),
               exit=dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                         coef=logit.coef_[0].tolist(), intercept=logit.intercept_.item()))
    (ROOT / "models" / (tag+".json")).write_text(json.dumps(obj, allow_nan=False))


def compare(panel, spotify, columns, level, video=None, audit=None):
    train = panel.split.eq("train")
    test = panel.split.eq("test")
    assert panel.loc[train, "target_week"].max() < panel.loc[test, "target_week"].min()
    assert not panel.duplicated(["chart", "origin", "credit_id" if level=="artist" else "song_id"]).any()
    history = panel[[f"score_lag_{i}" for i in range(4)]]
    base = pd.concat([history, pd.get_dummies(panel.chart, dtype=float)], axis=1)
    visual = panel[columns] if columns is not None else panel.loc[:, "weighted_image_width":"visual_diversity"]
    assert not any(visual.columns.str.startswith("y_"))
    specs = [("H", []), ("H+T", [visual])]
    if level == "artist":
        counts = ["uploader_snapshot_mean_" + name for name in
                  ("subscribers", "total_views", "video_count")]
        channel = np.log1p(panel[counts])
        channel["coverage"] = panel.uploader_song_coverage
        channel["channels"] = panel.uploader_channel_count
        specs.extend([("H+C", [channel]), ("H+T+C", [visual, channel])])
    if spotify is not None:
        assert spotify.index.equals(panel.index)
        specs.extend([(name+"+S", blocks+[spotify]) for name, blocks in specs])
        specs.extend([("H+A", [spotify[["age"]]]), ("H+T+A", [visual, spotify[["age"]]])])
    if video is not None:
        assert video.index.equals(panel.index)
        specs.extend([(name+"+V", blocks+[video]) for name, blocks in specs if "+A" not in name])
        specs.append(("H+D", [video[["video_age_days"]]]))
    results = []
    for name, blocks in specs:
        features = pd.concat(blocks, axis=1) if blocks else None
        imputer = None
        x = base.to_numpy()
        if blocks:
            imputer = SimpleImputer(strategy="median").fit(features[train])
            x = np.column_stack([x, imputer.transform(features)])
        model = HistGradientBoostingRegressor(loss="absolute_error", max_iter=80,
            max_leaf_nodes=15, min_samples_leaf=20, early_stopping=False, random_state=42)
        model.fit(x[train], panel.loc[train, "y_score"])
        score = np.maximum(0, model.predict(x[test]))
        classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        classifier.fit(x[train], panel.loc[train, "y_exit"])
        prob = classifier.predict_proba(x[test])[:, 1]
        if audit is not None:
            audit(name, x, score, prob)
        else:
            from predict import predict
            tag = ("video_" if name.endswith(("+D", "+V")) else "spotify_") + level + "_" + name.replace("+", "").lower()
            export(model, classifier, base, features, imputer, tag)
            inputs = pd.concat([panel[["chart"] + list(history.columns)], features], axis=1)
            loaded = predict(inputs.loc[test], tag)
            np.testing.assert_allclose(loaded.next_week_score, score, atol=1e-12, rtol=0)
            np.testing.assert_allclose(loaded.exit_probability, prob, atol=1e-12, rtol=0)
        exit_target = panel.loc[test, "y_exit"]
        results.append(dict(features=name, rows=int(test.sum()),
            mae=mean_absolute_error(panel.loc[test, "y_score"], score),
            brier=brier_score_loss(exit_target, prob), ap=average_precision_score(exit_target, prob)))
    if spotify is not None:
        for row in results:
            row["level"] = level
    return pd.DataFrame(results)



def run(song, artist, source):
    import json
    s = spotify(song, source)
    means = s.groupby([song[k] for k in KEY]).mean()
    a = artist[KEY].join(means, on=KEY, validate="one_to_one")[s.columns]
    def visual(level):
        return json.loads((ROOT / "models" / (level + ".json")).read_text())["visual"]
    result = pd.concat([compare(song, s, visual("song"), "song"),
                        compare(artist, a, visual("artist"), "artist")])
    assert result.rows.tolist() == [2240]*6 + [1917]*10
    result.to_csv(ROOT / "results/spotify_comparison.csv", index=False)


if __name__ == "__main__":
    import sys
    with threadpool_limits(2):
        run(pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2]), sys.argv[3])
