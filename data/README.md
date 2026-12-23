# Chart data and feature construction

This directory contains specifications only. Obtain authorized observations separately. Never submit source data or private outputs to this repository.

Each issue has region, country, date_from (ISO Friday), ranking (integer starting at 1), song and artist (the full printed byline). Six national charts have 20 ranks and four specialist lists have 10. Normalize case, whitespace and Unicode NFC. Identity is title plus byline for songs and the entire byline for credits. An issue must have every rank once. Use four consecutive weekly issues followed by one target issue. Drop windows with a missing issue. Missing songs on observed lists have score zero. Present songs receive (depth + 1 − rank) / depth. Sum over every next-week title for byline targets. Exit means absence next week.

The initial archive has 15,510 positions across 969 issues from 10 January 2025 through 20 November 2026. See [coverage](../results/history_audit/table_1.csv) and [partitions](../results/history_audit/table_3.csv). A separate three-week extension adds 30 issues beginning 27 November, 4 December and 11 December 2026, with 480 song and 422 byline rows. The extension uses only chart history.

| Group | Inputs and units | Byline treatment |
|---|---|---|
| H | Four scores starting at origin, ten chart indicators | Four byline totals and chart indicators |
| S | age in days since Spotify release, log1p of plays, primary artist monthly listeners and followers | Mean of each available transformed field over current songs |
| V | video_age_days since YouTube publication and log_video_views using log1p | Mean over current matched songs |
| T | Thumbnail availability, 24 image measures and 16 training PCA coordinates from frozen CLIP | Score-weighted pooling, coverage and diversity |
| C | Distinct uploader count, coverage and log1p of mean subscribers, channel views and upload counts | Byline only |

A and D isolate release age and video age. Exclude future dates from age fields. Use training medians for missing values. Platform counts captured 21 November 2026 support retrospective comparisons only. See [field definitions](feature_dictionary.csv), [types](schema.csv), [visual features](visual_schema.md) and the input order in each model. Histories and targets never use future platform counts.
