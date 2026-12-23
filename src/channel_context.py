"""Attach observed uploader channels to each credited byline's current chart portfolio."""
import pandas as pd

KEY = ["chart", "origin", "credit_id"]
METRICS = ("subscribers", "total_views", "video_count")


def attach_uploader_context(artists, songs, data):
    videos = pd.read_csv(data/"csv/youtube_video_channels.csv",
                         usecols=["youtube_url", "channel_id", "publish_date"]).dropna()
    videos["video_id"] = videos.youtube_url.str.extract(r"(?:v=|youtu\.be/)([\w-]{11})")
    videos = videos[["video_id", "channel_id", "publish_date"]].dropna().drop_duplicates()
    videos = videos[~videos.video_id.duplicated(keep=False)]
    channels = pd.read_csv(data/"csv/youtube_channels.csv",
                           usecols=["channel_id", "collected_at", *METRICS])
    portfolio = songs[KEY+["song_id", "video_id", "video_publish_date"]].merge(
        videos, on="video_id", how="left", validate="many_to_one")
    eligible = (portfolio.channel_id.notna() & portfolio.publish_date.le(portfolio.origin)
                & portfolio.video_publish_date.le(portfolio.origin))
    linked = portfolio.loc[eligible, KEY+["song_id", "channel_id"]]
    counts = portfolio.groupby(KEY).size()
    covered = linked.groupby(KEY).song_id.nunique().reindex(counts.index, fill_value=0)
    summary = covered.to_frame("uploader_linked_songs")
    summary["uploader_song_coverage"] = covered/counts
    unique = linked[KEY+["channel_id"]].drop_duplicates().merge(
        channels, on="channel_id", how="left", validate="many_to_one")
    groups = unique.sort_values("channel_id").groupby(KEY)
    summary["uploader_channel_ids"] = groups.channel_id.agg("|".join)
    summary["uploader_channel_count"] = groups.size().reindex(summary.index, fill_value=0)
    summary["uploader_snapshot_latest_utc"] = groups.collected_at.max()
    for metric in METRICS:
        summary[f"uploader_snapshot_mean_{metric}"] = groups[metric].mean()
        summary[f"uploader_snapshot_n_{metric}"] = groups[metric].count().reindex(summary.index, fill_value=0)
    return artists.merge(summary.reset_index(), on=KEY, how="left", validate="one_to_one")
