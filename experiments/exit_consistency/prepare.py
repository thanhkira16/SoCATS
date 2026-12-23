"""Regenerate the two private arrays and paired CPU controls from the repository panels."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

# Set before importing numpy. The PCA coordinates can vary with the BLAS kernel.
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
if os.environ.get("SOCATS_CPU", "Haswell") != "native":
    os.environ["OPENBLAS_CORETYPE"] = os.environ.get("SOCATS_CPU", "Haswell")

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "outputs"
WORK = HERE.parents[1] / "work" / "exit_consistency"
FIXED = ("train", "validation", "test", "followup")
PERIODS = pd.date_range("2025-08-01", periods=5, freq="13W-FRI")
KEY = ["chart", "origin", "credit_id"]
ITEM = ["chart", "origin", "song_id"]
LAGS = [f"score_lag_{i}" for i in range(4)]
EXTRA = [f"{name}_lag_{i}" for i in range(4) for name in ("count", "best")]
SCALARS = (
    "image_width image_height aspect_ratio sharpness blur_level dynamic_range center_saliency "
    "visual_balance symmetry foreground_ratio face_count face_area_ratio mean_brightness "
    "brightness_std mean_saturation contrast colorfulness dark_pixel_ratio bright_pixel_ratio "
    "text_area_ratio text_region_count edge_density image_entropy text_background_contrast"
).split()
PARAM = dict(max_iter=80, max_leaf_nodes=15, min_samples_leaf=20,
             early_stopping=False, random_state=42)
TRAINER = ("model.py", "train.py", "check_inputs.py", "requirements-school.txt", "PROTOCOL.txt")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def panels():
    songs = pd.read_csv(SOURCE / "level1_songs.csv")
    credits = pd.read_csv(SOURCE / "level2_credits.csv")
    images = pd.read_csv(SOURCE / "multimodal_song.csv",
                         usecols=ITEM + ["video_id", "thumbnail_available", "thumbnail_id",
                                         "video_publish_date"])
    songs = songs.merge(images, on=ITEM, how="left", validate="one_to_one")
    features = pd.read_csv(SOURCE / "thumbnail_features.csv").set_index("video_id")
    with np.load(SOURCE / "clip_embeddings.npz", allow_pickle=False) as z:
        clips = pd.DataFrame(z["vectors"].astype(float), index=z["video_id"])
    valid = songs.thumbnail_available.eq(1)
    assert songs.thumbnail_available.notna().all()
    assert features.index.is_unique and clips.index.is_unique
    assert songs.loc[valid, "thumbnail_id"].eq(songs.loc[valid, "video_id"].map(features.thumbnail_id)).all()
    assert songs.loc[valid, "video_publish_date"].le(songs.loc[valid, "origin"]).all()
    for df, key in [(songs, ITEM), (credits, KEY)]:
        assert not df.duplicated(key).any()
        assert (df.y_exit == (df.y_score == 0)).all()
        assert ((pd.to_datetime(df.target_week) - pd.to_datetime(df.origin)).dt.days == 7).all()
    return songs, credits, features[SCALARS], clips


def visuals(s, a, features, clips, cutoff):
    valid = s.thumbnail_available.eq(1)
    tr = sorted(set(s.loc[valid & s.target_week.lt(cutoff), "video_id"]))
    ids = sorted(set(s.loc[valid, "video_id"]))
    pca = PCA(n_components=16, svd_solver="full").fit(clips.loc[tr].to_numpy())
    names = [f"clip_pc_{i:02}" for i in range(1, 17)]
    coord = pd.DataFrame(pca.transform(clips.loc[ids].to_numpy()), index=ids, columns=names)
    z = s[["video_id"]].join(features, on="video_id").join(coord, on="video_id")[SCALARS + names]
    z.loc[~valid] = np.nan
    vectors = s.loc[valid, KEY + ["video_id"]].join(clips, on="video_id").groupby(KEY)
    n = vectors.size()
    sq = vectors[clips.columns.tolist()].sum().pow(2).sum(axis=1)
    div = (1 - (sq - n) / (n * (n - 1))).where(n.gt(1)).clip(0, 2)
    groups = [s[k] for k in KEY]
    den = z.notna().mul(s.score_lag_0, axis=0).groupby(groups).sum()
    avg = z.mul(s.score_lag_0, axis=0).groupby(groups).sum(min_count=1) / den.where(den.gt(0))
    avg["valid_thumbnails"] = s.groupby(KEY).thumbnail_available.sum()
    avg["thumbnail_coverage"] = s.groupby(KEY).thumbnail_available.mean()
    avg["visual_diversity"] = div
    v = avg.reindex(pd.MultiIndex.from_frame(a[KEY])).reset_index(drop=True)
    assert v.thumbnail_coverage.notna().all()
    z["thumbnail_available"] = s.thumbnail_available
    return z, v


def arrange(s, a):
    """Order songs by current rank and bylines by first member. Retain original row maps."""
    groups = sorted(s.groupby(["target_week", "chart"]).indices.items())
    weeks = sorted(s.target_week.unique())
    charts = sorted(s.chart.unique())
    n = len(groups)
    d = dict(x=np.zeros((n, 20, 4), np.float32), y=np.zeros((n, 20), np.int16),
             gid=np.zeros((n, 20), np.int16), artist=np.zeros((n, 20, 12), np.float32),
             ya=np.zeros((n, 20), np.float32), K=np.zeros(n, np.int16), G=np.zeros(n, np.int16),
             week=np.zeros(n, np.int16), chart=np.zeros(n, np.int16))
    sm = np.full((n, 20), -1, np.int32)
    am = sm.copy()
    index = a.set_index(["chart", "target_week", "credit_id"]).index
    for i, ((w, c), rows) in enumerate(groups):
        songs = s.iloc[rows].sort_values("score_lag_0", ascending=False)
        k = len(songs)
        ids, credits = pd.factorize(songs.credit_id, sort=False)
        g = len(credits)
        assert k == songs.depth.iloc[0] and k in (10, 20)
        np.testing.assert_allclose(songs.score_lag_0 * k, np.arange(k, 0, -1))
        ai = index.get_indexer([(c, w, j) for j in credits])
        assert (ai >= 0).all()
        parents = a.iloc[ai]
        d["week"][i], d["chart"][i] = weeks.index(w), charts.index(c)
        d["K"][i], d["G"][i] = k, g
        d["x"][i, :k] = songs[LAGS]
        d["y"][i, :k] = np.rint(songs.y_score * k).astype(int)
        d["gid"][i, :k] = ids
        d["artist"][i, :g] = parents[LAGS + EXTRA]
        d["ya"][i, :g] = parents.y_score
        sm[i, :k], am[i, :g] = songs.index, ai
        np.testing.assert_allclose(np.bincount(ids, weights=d["y"][i, :k]) / k,
                                   parents.y_incumbent, atol=1e-7)
        assert np.all(parents.y_exit.to_numpy()[ids] <= songs.y_exit.to_numpy())
    for idx, df in [(sm, s), (am, a)]:
        np.testing.assert_array_equal(np.sort(idx[idx >= 0]), np.arange(len(df)))
    assert (n, len(s), len(a)) == (889, 14230, 12464)
    return d, sm, am, weeks, charts


def two_weeks(d, weeks, s, a, sm, am):
    """Only score t+2 when the chart is observed there. A returning key can survive."""
    keep = np.ones(len(sm), bool)
    out = {}
    for df, rows, key, field in [(s, sm, ITEM, "y"), (a, am, KEY, "ya")]:
        t = (pd.to_datetime(df.origin) + pd.Timedelta(weeks=2)).dt.strftime("%Y-%m-%d")
        found = pd.MultiIndex.from_arrays([df.chart, t]).isin(pd.MultiIndex.from_frame(df[KEY[:2]]))
        assert (found[rows[:, 0], None] == np.where(rows >= 0, found[rows], found[rows[:, 0], None])).all()
        keep &= found[rows[:, 0]]
        ix = pd.MultiIndex.from_arrays([df.chart, t, df[key[-1]]])
        values = df.set_index(key).score_lag_0.reindex(ix, fill_value=0).to_numpy()
        out[field] = np.where(rows >= 0, values[rows], 0).astype("float32")
    out["y"] = np.rint(out["y"] * d["K"][:, None]).astype("int16")
    current = np.array(weeks)[d["week"]]
    target = (pd.to_datetime(current) + pd.Timedelta(weeks=1)).strftime("%Y-%m-%d").to_numpy()
    keep &= target <= "2026-11-06"
    out["testpart"] = np.select([target <= "2026-05-01", target <= "2026-07-31"], [0, 1], default=2)
    for i, (_, lo, hi) in enumerate(d["splits"]):
        first, end = current[lo], min(current[hi - 1], "2026-11-06")
        cutoff = (pd.Timestamp(first) - pd.Timedelta(weeks=2)).date().isoformat()
        out[f"tr{i}"] = np.flatnonzero(keep & (target <= cutoff))
        out[f"te{i}"] = np.flatnonzero(keep & (target >= first) & (target <= end))
        assert target[out[f"tr{i}"]].max() <= cutoff
    out["week"] = np.searchsorted(weeks, target)
    return out


def controls(df, z, train, test, artist):
    """Match the chronological CPU experiment, retaining the original training-row order."""
    chart = pd.get_dummies(df.chart, dtype=float).to_numpy()
    history = np.column_stack([df[LAGS], chart])
    visual = SimpleImputer(strategy="median").fit(z.loc[train]).transform(z)
    current = np.column_stack([chart, df.score_lag_0])
    data = {"Current": current, "History": history, "Full": np.column_stack([history, visual])}
    if artist:
        data["Portfolio"] = np.column_stack([df[LAGS + EXTRA], chart])
    y, e = df.y_score.to_numpy(), df.y_exit.to_numpy()
    x0 = df.score_lag_0.to_numpy()
    preds = {"sc_Persistence": x0}
    for name, x in data.items():
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000))
        preds["ex_" + name] = lr.fit(x[train], e[train]).predict_proba(x)[:, 1]
        if name != "Current":
            reg = HistGradientBoostingRegressor(loss="absolute_error", **PARAM)
            preds["sc_" + name] = np.maximum(0, reg.fit(x[train], y[train]).predict(x))
    reg = HistGradientBoostingRegressor(loss="absolute_error", **PARAM)
    preds["sc_Residual"] = np.maximum(0, x0 + reg.fit(history[train], (y - x0)[train]).predict(history))
    clf = HistGradientBoostingClassifier(**PARAM)
    preds["ex_Nonlinear"] = clf.fit(history[train], e[train]).predict_proba(history)[:, 1]
    return {k: np.where(test, v, np.nan) for k, v in preds.items()}


def build(work, skip_controls=False):
    if not __debug__:
        raise RuntimeError("Checks require normal Python without -O")
    work.mkdir(parents=True, exist_ok=True)
    if (work / "work").exists():
        raise RuntimeError("Use a new destination. This directory contains a training run.")
    s, a, features, clips = panels()
    d, sm, am, weeks, charts = arrange(s, a)
    splits, baselines = [], {}
    for i, start in enumerate([None, *PERIODS]):
        if start is None:
            tr = s.split.eq("train").to_numpy()
            te = ~tr
        else:
            end = (start + pd.Timedelta(weeks=12)).date().isoformat()
            tr = s.target_week.lt(start.date().isoformat()).to_numpy()
            te = (~tr) & s.target_week.le(end).to_numpy()
        cut = s.loc[~tr, "target_week"].min()
        zs, za = visuals(s, a, features, clips, cut)
        vv = SimpleImputer(strategy="median").fit_transform(zs.loc[tr])
        vals = SimpleImputer(strategy="median").fit(zs.loc[tr]).transform(zs)
        vals = ((vals - vv.mean(axis=0)) / np.maximum(vv.std(axis=0), 1e-6)).clip(-6, 6)
        d[f"img{i}"] = np.where(sm[:, :, None] >= 0, vals[sm], 0).astype(np.float16)
        train, test = np.flatnonzero(tr[sm[:, 0]]), np.flatnonzero(te[sm[:, 0]])
        np.testing.assert_array_equal(train, np.arange(test.min()))
        np.testing.assert_array_equal(test, np.arange(test.min(), test.max() + 1))
        assert d["week"][train].max() < d["week"][test].min()
        splits.append([len(train), int(test.min()), int(test.max() + 1)])
        print(f"Split {i}: {len(train)} training issues, {len(test)} evaluation issues", flush=True)
        if not skip_controls:
            for df, z, rows, tag in [(s, zs, sm, "song"), (a, za, am, "credit")]:
                masks = [np.isin(np.arange(len(df)), rows[idx][rows[idx] >= 0]) for idx in (train, test)]
                assert not (masks[0] & masks[1]).any()
                preds = controls(df, z, *masks, tag == "credit")
                for key, p in preds.items():
                    baselines[f"{i}_{tag}_{key}"] = np.where(rows[test] >= 0, p[rows[test]], 0.)
    d["splits"] = np.array(splits, np.int32)
    d["testpart"] = np.array([FIXED.index(x) for x in s.iloc[sm[:, 0]].split], np.int16)
    delayed = two_weeks(d, weeks, s, a, sm, am)
    np.savez_compressed(work / "charts.npz", **d)
    np.savez_compressed(work / "delayed.npz", **delayed)
    if not skip_controls:
        np.savez_compressed(work / "controls.npz", **baselines)
    (work / "calendar.json").write_text(json.dumps(dict(weeks=weeks, charts=charts), indent=2), "utf-8")
    ref = json.loads((HERE / "frozen/reference_manifest.json").read_text("utf-8"))
    for name in TRAINER:
        src = HERE / "frozen" / name
        if digest(src) != ref[name]:
            raise ValueError(f"Changed trainer or protocol: {name}")
        shutil.copyfile(src, work / name)
    files = ["charts.npz", "delayed.npz", *TRAINER]
    manifest = {n: digest(work / n) for n in files}
    for n in files[:2]:
        print(n, "matches archived inputs" if manifest[n] == ref[n] else "differs from archive, verify platform")
    (work / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), "utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--skip-controls", action="store_true", help="Only prepare arrays for training")
    args = parser.parse_args()
    with threadpool_limits(1):
        build(args.work.resolve(), args.skip_controls)
