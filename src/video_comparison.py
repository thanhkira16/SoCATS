"""Fixed-split retrospective comparisons with video age and November views."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from spotify_comparison import spotify, KEY, ROOT, compare
import json

OUT = ROOT / "results"


def video_features(song, artist, source):
    raw = pd.read_csv(source,
                      usecols=["youtube_url", "youtube_views", "youtube_collected_at",
                               "youtube_publish_date", "youtube_status"])
    assert raw.youtube_status.eq("ok").all() and raw.youtube_views.ge(0).all()
    assert raw.youtube_collected_at.str.startswith("2026-11-21").all()
    raw["video_id"] = raw.youtube_url.str.extract(r"(?:v=|youtu\.be/)([\w-]{11})")
    lookup = raw[["video_id", "youtube_views", "youtube_publish_date"]].drop_duplicates()
    assert lookup.video_id.notna().all() and lookup.video_id.is_unique
    matched = song.join(lookup.set_index("video_id"), on="video_id", validate="many_to_one")
    age = (pd.to_datetime(song.origin) - pd.to_datetime(matched.youtube_publish_date)).dt.days
    valid = age.ge(0) & matched.youtube_publish_date.eq(song.video_publish_date)
    video = pd.DataFrame({"video_age_days": age, "log_video_views": np.log1p(matched.youtube_views)}).where(valid)
    assert video.notna().all(axis=1).equals(valid)
    means = video.groupby([song[k] for k in KEY]).mean()
    pooled = artist[KEY].join(means, on=KEY, validate="one_to_one")[video.columns]
    return video, pooled


def run(song, artist, source):
    s = spotify(song, source)
    means = s.groupby([song[k] for k in KEY]).mean()
    a = artist[KEY].join(means, on=KEY, validate="one_to_one")[s.columns]
    st, at = [json.loads((ROOT / "models" / (level+".json")).read_text())["visual"]
              for level in ("song", "artist")]
    v, av = video_features(song, artist, source)
    results, coverage = [], []
    for panel, sp, cols, level in [(song,s,st,"song"), (artist,a,at,"artist")]:
        x = v if level == "song" else av
        for split in ["train", "test"]:
            subset = x[panel.split.eq(split)]
            coverage.append(dict(level=level, split=split, rows=len(subset),
                                 covered=int(subset.notna().all(axis=1).sum())))
        print(coverage[-2:], flush=True)
        results.append(compare(panel, sp, cols, level, video=x))
    result = pd.concat(results, ignore_index=True)
    assert len(result)==30 and not result.duplicated(["level","features"]).any()
    prior = pd.read_csv(OUT / "spotify_comparison.csv")
    controls = result[~result.features.str.contains(r"[VD]")].reset_index(drop=True)
    pd.testing.assert_frame_equal(prior, controls, atol=1e-12, rtol=0)
    result.to_csv(OUT / "video_comparison.csv", index=False)
    pd.DataFrame(coverage).to_csv(OUT / "video_coverage.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(2):
        import sys
        run(pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2]), sys.argv[3])
