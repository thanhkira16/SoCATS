"""Retrospective artist-level comparison. Channel snapshots postdate the test set."""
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


def compare(panel):
    train = panel.split.eq("train")
    test = panel.split.eq("test")
    assert panel.loc[train, "target_week"].max() < panel.loc[test, "target_week"].min()
    assert not panel.duplicated(["chart", "origin", "credit_id"]).any()
    history = panel[[f"score_lag_{i}" for i in range(4)]]
    base = pd.concat([history, pd.get_dummies(panel.chart, dtype=float)], axis=1)
    visual = panel.loc[:, "weighted_image_width":"visual_diversity"]
    assert visual.shape[1] == 43 and not any(visual.columns.str.startswith("y_"))
    counts = ["uploader_snapshot_mean_" + name for name in
              ("subscribers", "total_views", "video_count")]
    channel = np.log1p(panel[counts])
    channel["coverage"] = panel.uploader_song_coverage
    channel["channels"] = panel.uploader_channel_count
    results = []
    for name, blocks in [("H", []), ("H+C", [channel]), ("H+T", [visual]),
                         ("H+T+C", [visual, channel])]:
        features = pd.concat(blocks, axis=1) if blocks else None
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
        exit_target = panel.loc[test, "y_exit"]
        results.append(dict(features=name, rows=int(test.sum()),
            mae=mean_absolute_error(panel.loc[test, "y_score"], score),
            brier=brier_score_loss(exit_target, prob), ap=average_precision_score(exit_target, prob)))
    return pd.DataFrame(results)


if __name__ == "__main__":
    from benchmark import linked_songs, panels, OUT, KEY
    with threadpool_limits(2):
        songs = linked_songs()
        artists = pd.read_csv(OUT / "level2_credits.csv")
        with np.load(OUT / "clip_embeddings.npz") as archive:
            vectors = pd.DataFrame(archive["vectors"].astype(float), index=archive["video_id"])
        cutoff = songs.loc[songs.split.eq("validation"), "target_week"].min()
        panel, visual = panels(songs, artists, vectors, cutoff)[1]
        context = pd.read_csv(OUT / "enriched_artist.csv",
                              usecols=lambda c: c in KEY or c.startswith("uploader_"))
        panel = panel.merge(context, on=KEY, how="left", validate="one_to_one")
        results = compare(panel)
    results.to_csv(ROOT / "results/channel_comparison.csv", index=False)
    print(results)

