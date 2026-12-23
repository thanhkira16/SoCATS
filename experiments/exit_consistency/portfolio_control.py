"""Refit chart-only controls and compare weekly paired losses with archived scores."""

from prepare import SOURCE, HERE, LAGS, KEY, PARAM, PERIODS
from scoring import paired, project
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

OUT = HERE / "results"


def forecasts(df, train, test):
    x = np.column_stack([df[LAGS], pd.get_dummies(df.chart, dtype=float)])
    return (
        HistGradientBoostingClassifier(**PARAM)
        .fit(x[train], df.y_exit[train])
        .predict_proba(x[test])[:, 1]
    )


def evaluate(songs, artists, start, end, cut):
    masks = []
    for df in (songs, artists):
        train = df.target_week.lt(cut)
        test = df.target_week.between(start, end)
        masks.append((df[train], df[test], forecasts(df, train, test)))
    _, s, p = masks[0]
    train, a, q = masks[1]
    gone = train[train.y_incumbent.eq(0)]
    rate = (gone.y_score.gt(0).sum() + 0.5) / (len(gone) + 1)
    j = a.set_index(KEY).index.get_indexer(pd.MultiIndex.from_frame(s[KEY]))
    assert (j >= 0).all() and np.bincount(j).tolist() == a.count_lag_0.tolist()
    product = np.ones(len(a))
    np.multiply.at(product, j, p)
    predicted = product * (1 - rate)
    assert (predicted[j] <= p).all()
    frames = []
    for model, (u, v) in {
        "Product": (p, predicted),
        "PoolNonlinear": project(p, q, j),
    }.items():
        parts = []
        for df, risk, level in [(s, u, "song"), (a, v, "credit")]:
            err = (risk - df.y_exit) ** 2
            part = err.groupby(df.target_week).agg(["size", "sum"])
            part.columns = [level + "s", level + "_sse"]
            parts.append(part)
        frames.append(
            pd.concat(parts, axis=1).assign(model=model, replacement_rate=rate)
        )
    return pd.concat(frames).reset_index()


def contrasts(weekly):
    records = []
    for period, frame in weekly.groupby("period"):
        methods = {
            name: {col: g[col].to_numpy() for col in g}
            for name, g in frame.groupby("model")
        }
        for name, ref in [
            ("Product", "PoolNonlinear"),
            ("PoolNonlinear", "Nonlinear"),
            ("ClipNonlinear", "PoolNonlinear"),
            ("JOINT", "PoolNonlinear"),
            ("PoolLIST", "LIST"),
        ]:
            for block in (2, 3, 4, 6):
                result = paired(methods[name], methods[ref], "brier", block)
                records.append(
                    dict(
                        period=period, model=name, reference=ref, block=block, **result
                    )
                )
    return pd.DataFrame(records)


def run():
    songs, artists = [
        pd.read_csv(SOURCE / f) for f in ["level1_songs.csv", "level2_credits.csv"]
    ]
    rolled = [
        evaluate(
            songs,
            artists,
            str(t.date()),
            str((t + pd.Timedelta(weeks=12)).date()),
            str(t.date()),
        )
        for t in PERIODS
    ]
    fixed = evaluate(songs, artists, "2026-08-07", "2026-11-06", "2026-05-08")
    raw = pd.concat(
        [pd.concat(rolled).assign(period="rolling65"), fixed.assign(period="test")]
    )
    archived = pd.read_csv(OUT / "weekly.csv")
    pieces = []
    for period, g in raw.groupby("period"):
        original = archived[archived.period.eq(period)]
        ref = original[original.model.eq("PoolNonlinear")].sort_values("week")
        calc = g[g.model.eq("PoolNonlinear")].sort_values("target_week")
        fields = ["songs", "credits", "song_sse", "credit_sse"]
        np.testing.assert_allclose(calc[fields], ref[fields], atol=1e-10, rtol=1e-10)
        pred = g[g.model.eq("Product")].sort_values("target_week").copy()
        pred["week"] = ref.week.values
        pieces.append(pred)
    data = pd.concat(pieces)
    data.to_csv(OUT / "product_weekly.csv", index=False)
    result = contrasts(pd.concat([archived[archived.period.isin(data.period)], data]))
    result.to_csv(OUT / "block_sensitivity.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    run()
