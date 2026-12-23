"""Fit both forecast tasks on entirely invented weekly charts in a temporary directory."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from benchmark import SCALARS, evaluate, panels
from build import MARKETS, SPECIAL, build
from temporal_comparisons import exit_baseline


def run(folder):
    rng = np.random.default_rng(42)
    rows = []
    for chart in sorted(MARKETS | SPECIAL):
        depth = 20 if chart in MARKETS else 10
        for date in pd.date_range("2026-03-20", periods=24, freq="W-FRI"):
            for rank, number in enumerate(rng.choice(40, depth, replace=False), 1):
                rows.append((chart, chart.split()[0], date, rank, f"Toy song {number}", f"Toy act {number // 2}"))
    archive = folder / "invented.csv"
    pd.DataFrame(rows, columns=["region","country","date_from","ranking","song","artist"]).to_csv(archive, index=False)
    build([archive], folder)
    songs = pd.read_csv(folder / "level1_songs.csv")
    artists = pd.read_csv(folder / "level2_credits.csv")
    songs["video_id"] = songs.song_id
    songs["thumbnail_available"] = 1
    ids = sorted(songs.song_id.unique())
    descriptors = pd.DataFrame(rng.random((len(ids), len(SCALARS))), index=ids, columns=SCALARS)
    songs = songs.join(descriptors, on="video_id")
    vectors = rng.normal(size=(len(ids), 512))
    embeddings = pd.DataFrame(vectors / np.linalg.norm(vectors, axis=1, keepdims=True), index=ids)
    cutoff = songs.loc[songs.split.eq("validation"), "target_week"].min()
    for level, (panel, visual) in zip(("Song","Artist"), panels(songs, artists, embeddings, cutoff)):
        metrics = list(evaluate(panel, visual, level, panel.split.eq("train"),
                                {"test": panel.split.eq("test")}, True, []))
        assert all(row["n"] == panel.split.eq("test").sum() for row in metrics)
        assert {row["task"] for row in metrics} == {"score", "exit"}
        assert np.isfinite(exit_baseline(panel, level, ["test"])[0][-2:]).all()
        print(f"{level}: verified synthetic score and exit forecasts")


if __name__ == "__main__":
    with TemporaryDirectory() as folder, threadpool_limits(limits=2):
        run(Path(folder))
