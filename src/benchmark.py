"""Construct and evaluate the retrospective thumbnail-augmented song and artist panels."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, mean_absolute_error, r2_score, root_mean_squared_log_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from build import normalized, identifier
from channel_context import attach_uploader_context
from models import estimators, LAGS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/benchmark"
RESULTS = ROOT / "results"
KEY = ["chart", "origin", "credit_id"]
PCS = [f"clip_pc_{i:02}" for i in range(1, 17)]
SCALARS = [
    "image_width", "image_height", "aspect_ratio", "sharpness", "blur_level", "dynamic_range",
    "center_saliency", "visual_balance", "symmetry", "foreground_ratio", "face_count", "face_area_ratio",
    "mean_brightness", "brightness_std", "mean_saturation", "contrast", "colorfulness",
    "dark_pixel_ratio", "bright_pixel_ratio", "text_area_ratio", "text_region_count",
    "edge_density", "image_entropy", "text_background_contrast",
]


def linked_songs():
    mapping = pd.read_csv(ROOT/"data/csv/video_filename_mapping.csv").dropna(subset=["video_id"])
    mapping["song_id"] = [identifier("song", normalized(s), normalized(a))
                          for s, a in zip(mapping.song, mapping.artist)]
    mapping = mapping[["song_id", "video_id"]].drop_duplicates()
    mapping = mapping[~mapping.song_id.duplicated(False) & ~mapping.video_id.duplicated(False)]
    dates = pd.read_csv(ROOT/"data/csv/charts_all_with_missing.csv", usecols=["youtube_url", "youtube_publish_date"])
    dates["video_id"] = dates.youtube_url.str.extract(r"(?:v=|youtu\.be/)([\w-]{11})")
    published = dates.dropna().groupby("video_id").youtube_publish_date.max()
    mapping["video_publish_date"] = mapping.video_id.map(published)
    songs = pd.read_csv(OUT/"level1_songs.csv").merge(mapping, how="left", validate="many_to_one")
    songs = songs.merge(pd.read_csv(OUT/"thumbnail_features.csv"), on="video_id", how="left", validate="many_to_one")
    usable = songs.thumbnail_id.notna() & songs.video_publish_date.notna() & songs.video_publish_date.le(songs.origin)
    songs["thumbnail_available"] = usable.astype(int)
    songs.loc[~usable, SCALARS + ["thumbnail_id"]] = np.nan
    return songs


def panels(songs, artists, embeddings, cutoff):
    valid = songs.thumbnail_available.eq(1)
    training_ids = sorted(songs.loc[valid & songs.target_week.lt(cutoff), "video_id"].unique())
    all_ids = sorted(songs.loc[valid, "video_id"].unique())
    pca = PCA(n_components=len(PCS), svd_solver="full").fit(embeddings.loc[training_ids].to_numpy())
    projected = pd.DataFrame(pca.transform(embeddings.loc[all_ids].to_numpy()), index=all_ids, columns=PCS)
    song = songs.join(projected, on="video_id")
    song.loc[~valid, PCS] = np.nan
    vectors = song.loc[valid, KEY+["video_id"]].join(embeddings, on="video_id")
    # For unit vectors the pairwise cosine mean follows from the squared norm of the sum.
    grouped = vectors.groupby(KEY)
    n = grouped.size()
    squared = grouped[embeddings.columns.tolist()].sum().pow(2).sum(axis=1)
    diversity = (1-(squared-n)/(n*(n-1))).where(n.gt(1)).clip(0, 2)
    visual = song[SCALARS+PCS]
    weights = song.score_lag_0
    groupers = [song[k] for k in KEY]
    numerator = visual.mul(weights, axis=0).groupby(groupers).sum(min_count=1)
    denominator = visual.notna().mul(weights, axis=0).groupby(groupers).sum()
    portfolio = numerator.div(denominator.where(denominator.gt(0))).add_prefix("weighted_")
    portfolio["valid_thumbnails"] = song.groupby(KEY).thumbnail_available.sum()
    portfolio["thumbnail_coverage"] = song.groupby(KEY).thumbnail_available.mean()
    portfolio["visual_diversity"] = diversity
    artist = artists.merge(portfolio.reset_index(), on=KEY, validate="one_to_one", how="left")
    assert artist.thumbnail_coverage.notna().all() and len(artist)==len(artists)
    return [(song, SCALARS+PCS+["thumbnail_available"]),
            (artist, portfolio.columns.tolist())]


def design(panel, visual, train):
    indicators = pd.get_dummies(panel.chart, dtype=float)
    measured = SimpleImputer(strategy="median").fit(panel.loc[train, visual])
    return np.column_stack([panel[LAGS], indicators, measured.transform(panel[visual])])


def evaluate(panel, visual, level, train, partitions, rolling, weekly):
    x = design(panel, visual, train)
    y = panel.y_score
    models = estimators()
    if rolling:
        models = {"HistGBoost": models["HistGBoost"]}
    predictions = {"Persistence": panel.score_lag_0.to_numpy()}
    for name, model in models.items():
        model.fit(x[train], y[train])
        predictions[name] = np.maximum(0, model.predict(x))
    logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    logistic.fit(x[train], panel.loc[train, "y_exit"])
    prevalence = panel.chart.map(panel[train].groupby("chart").y_exit.mean()).to_numpy()
    probabilities = {"Chart prevalence": prevalence, "Logistic": logistic.predict_proba(x)[:,1]}
    for split, mask in partitions.items():
        assert panel.loc[train,"target_week"].max() < panel.loc[mask,"target_week"].min()
        common = dict(level=level, split=split, n=int(mask.sum()))
        audit = panel.loc[mask, ["target_week"]].copy()
        audit["persistence_abs_error"] = abs(predictions["Persistence"][mask] - y[mask])
        audit["histgboost_abs_error"] = abs(predictions["HistGBoost"][mask] - y[mask])
        audit["logistic_sq_error"] = (probabilities["Logistic"][mask] - panel.loc[mask, "y_exit"])**2
        audit["prevalence_sq_error"] = (probabilities["Chart prevalence"][mask] - panel.loc[mask, "y_exit"])**2
        audit["n"] = 1
        totals = audit.groupby("target_week", as_index=False).sum()
        weekly.append(totals.assign(level=level, split=split))
        for name, pred in predictions.items():
            actual = y[mask]
            forecast = pred[mask]
            mae = mean_absolute_error(actual, forecast)
            yield dict(**common, model=name, task="score", mae=mae, nmae=mae/actual.mean(),
                       r2=r2_score(actual,forecast), rmsle=root_mean_squared_log_error(actual,forecast))
        for name, pred in probabilities.items():
            actual = panel.loc[mask, "y_exit"]
            yield dict(**common, model=name, task="exit", brier=brier_score_loss(actual,pred[mask]),
                       ap=average_precision_score(actual,pred[mask]))


def run():
    songs = linked_songs()
    artists = pd.read_csv(OUT/"level2_credits.csv")
    with np.load(OUT/"clip_embeddings.npz") as archive:
        embeddings = pd.DataFrame(archive["vectors"].astype(float), index=archive["video_id"])
    cutoff = songs.loc[songs.split.eq("validation"), "target_week"].min()
    weekly = []
    scores = []
    coverage = []
    starts = pd.date_range("2025-08-01", periods=5, freq="13W-FRI")
    for start in [None, *starts]:
        first = start.date().isoformat() if start is not None else cutoff
        for level, (panel, visual) in zip(("Song","Artist"), panels(songs, artists, embeddings, first)):
            if start is None:
                if level == "Artist":
                    panel = attach_uploader_context(panel, songs, ROOT/"data")
                panel.to_csv(OUT/f"enriched_{level.lower()}.csv", index=False, float_format="%.9g")
                for split, group in panel.groupby("split"):
                    fraction = group.thumbnail_available if level == "Song" else group.thumbnail_coverage
                    coverage.append(dict(level=level, split=split, n=len(group), covered=int(fraction.gt(0).sum()),
                                         complete=int(fraction.eq(1).sum()), mean_fraction=fraction.mean()))
                partitions = {s: panel.split.eq(s) for s in ["validation","test","followup"]}
                train = panel.split.eq("train")
            else:
                end = (start+pd.Timedelta(weeks=12)).date().isoformat()
                partitions = {first: panel.target_week.between(first,end)}
                train = panel.target_week.lt(first)
            scores.extend(evaluate(panel,visual,level,train,partitions,start is not None,weekly))
    pd.concat(weekly, ignore_index=True).to_csv(RESULTS/"benchmark_weekly.csv", index=False)
    pd.DataFrame(coverage).to_csv(RESULTS/"thumbnail_coverage.csv", index=False)
    pd.DataFrame(scores).to_csv(RESULTS/"benchmark_metrics.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
