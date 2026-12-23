# SoCATS

SoCATS links four weeks of Southeast Asian music chart history to next-week score and exit outcomes at two levels: a song and its printed artist credit. A credited artist can remain on a chart through titles that were absent at the forecast origin.

## Data documentation

- [Field dictionary](data/feature_dictionary.csv) — definitions for the 58 song-level and 77 credited-artist fields.
- [Core panel schema](data/schema.csv) — data types, roles and nullability for chart history and outcome fields.
- [Visual and channel metadata](data/visual_schema.md) — thumbnail measurement, pooling, timing and missingness.

The feature dictionary contains one entry per field. Chart observations, entity mappings, channel records, images and embeddings are withheld. Section 11 of the [Official Southeast Asia Charts terms of use](https://www.officialseacharts.com/privacypolicy) restricts reproduction and redistribution of site content.

## Reproduce the aggregate checks

Use Python 3.12 and run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python src/verify_results.py
python src/verify_intervals.py
python src/synthetic_demo.py
```

The first check recomputes 64 MAE and Brier scores from weekly error totals. The second recomputes paired moving-block bootstrap intervals for test MAE. The synthetic example generates fictional songs, credits and features in a temporary directory and executes the score and exit pipelines at both levels.

The source includes panel construction, model settings, PCA, chronological evaluation and the chart-plus-score exit baseline. The results directory contains aggregate metrics and weekly sums. Average precision requires individual outcomes and predictions to recompute. Refitting the empirical models requires the restricted inputs.

## Trained forecasts

The [model weights](models/) are verified refits of the main chronological training partition (target weeks through 1 May 2026). Each level has a histogram gradient boosting score regressor and a logistic exit classifier. The weights include chart encoding, predictor order, training medians and logistic standardization. Inputs are prepared song or credited-artist observations as defined in the [feature dictionary](data/feature_dictionary.csv). Each input CSV needs the chart, four score lags and all visual columns named in the corresponding JSON. Use blank cells for unavailable measurements and set coverage fields according to their definitions.

```sh
python src/predict.py song prepared_songs.csv song_forecasts.csv
python src/predict.py artist prepared_artists.csv artist_forecasts.csv
```

Outputs are the nonnegative next-week score in chart points normalized by chart depth, and the probability of exit. For an eligible unit-normalized 512-dimensional thumbnail embedding, the training PCA projection is `(embedding - mean) @ components.T` using the two arrays in `models/clip_pca.npz`. Artist inputs pool the resulting song-level coordinates using the current chart scores.

The [checkpoint verification results](results/model_verification.csv) report MAE, Brier score and average precision on validation, test and follow-up observations. These files contain aggregate results. Individual observations, embeddings and predictions remain private. Thumbnail-augmented comparisons and rolling fits are reported in the [benchmark results](results/benchmark_metrics.csv).

## Artist forecasts with YouTube channel features

The [artist comparison](results/channel_comparison.csv) covers 1,917 observations over 14 test Fridays. H includes chart identity and four scores. T adds thumbnail features. C adds the five [uploader features](data/visual_schema.md). The 21 November 2026 snapshot postdates the test period, so the comparisons involving C are retrospective.

Adding C to H raised average precision from 0.4749 to 0.4801 and reduced Brier from 0.08273 to 0.08251. The current H+T byline MAE is 0.129942.

With authorized inputs, run `python src/channel_comparison.py` after building the enriched artist panel with `src/benchmark.py`. The comparison recomputes PCA using training data. The refit used Python 3.11, NumPy 2.4.6, pandas 3.0.3 and scikit-learn 1.9.0.

## Linked song and byline exits

The [replication guide](experiments/exit_consistency/) covers the chart-only comparison of Trees, MOVE, LIST and JOINT, the projection and clipping repairs, the Product baseline, the five-seed JOINT ablation, and the paired temporal block bootstrap. The [aggregate results](experiments/exit_consistency/results/) include weekly totals and per-seed summaries.

The [feature dictionary](data/feature_dictionary.csv), [schemas](data/), [source code](src/), synthetic example, fitted models, PCA transform, and verification results accompany the study. The checks in the replication guide work from aggregate outputs. Empirical refitting requires authorized chart data and the original thumbnails for visual models. Individual records, feature values, and predictions are restricted.

## Artist models with channel features

Each of artist_hc.json and artist_htc.json contains a score regressor and an exit classifier. Supply the original nonnegative channel means, coverage and channel count in the prepared artist CSV. The predictor applies log1p to the three means before median imputation. The HTC variant also needs the thumbnail features. These retrospective refits reproduced the [channel comparison](results/channel_comparison.csv) on 1,917 test observations. Predictions after JSON reload matched both fitted estimators within absolute tolerance 1e-12.

    python src/predict.py artist_hc prepared_artists.csv hc.csv
    python src/predict.py artist_htc prepared_artists.csv htc.csv

## Chart-only neural networks

The MOVE, LIST and JOINT state dictionaries are fixed-split refits using the first 599 chart issues through 1 May 2026, seed 831, 48 epochs, batch size 16 and width 64. The [network configuration](models/networks.json) gives chart order, the training replacement rate and combined Brier scores for 4,157 observations from 7 August through 6 November 2026. These single fits are separate from the rolling 65-week estimates and multi-seed averages. The JOINT result matches the full model at seed 831 in the ablation study.

Use the [audit environment](experiments/exit_consistency/requirements-audit.txt) and run `python src/load_network.py` to check all three files. Use load_network("JOINT") to obtain the evaluation model and chart order. Follow arrange in [prepare.py](experiments/exit_consistency/prepare.py) for input layout. Pass song histories, byline histories, chart depth, byline count, local membership indices, one-hot chart and a zero image tensor of shape (batch, 20, 41). The first four outputs are song score, song exit risk, byline score and byline exit risk. Reloaded outputs matched all four original tensors exactly on the fixed test weeks.

## Retrospective Spotify comparison

[Aggregate results](results/spotify_comparison.csv) cover 2,240 song and 1,917 credited-artist test windows. The 21 November 2026 snapshots postdate the test weeks. Their performance cannot establish real-time forecast accuracy. The history-only and age controls separate this comparison from the 65-week consistency study.

Each spotify_LEVEL_SUFFIX.json contains a score regressor and an exit classifier. The suffix lists the following blocks in order. The JSON visual array lists **all** additional input columns in order, including non-image fields.

- H uses chart and four scores. T adds training-basis thumbnail features.
- A is age in days at the origin. Leave missing or negative ages blank.
- S includes A and the natural log of one plus each count (plays, primary_artist_monthly_listeners, primary_artist_followers). For a printed byline, average each available transformed field over current songs before imputation. The primary artist may differ from the byline.
- C uses log1p of mean subscribers, total views and video count across linked uploaders, then untransformed coverage and channels (song linkage fraction and distinct channel count). Pass transformed values for the Spotify-series JSON files. Blank fields use stored training medians.

Run from the repository root with Python 3.11 and the [comparison dependencies](requirements-spotify.txt).

    python src/verify_spotify.py
    python src/predict.py spotify_song_hs prepared_songs.csv scores.csv
    python src/predict.py spotify_artist_hcs prepared_artists.csv scores.csv

The check uses synthetic rows. For empirical replication with authorized inputs, run the following in a working copy. This refits and overwrites the comparison weights and metrics.

    python src/spotify_comparison.py song_panel.csv artist_panel.csv spotify_capture.csv

Use the prepared panels with ISO dates, train-only PCA, the existing channel fields and fixed splits. The capture uses region, date_from, song, artist and the spotify_ fields referenced in [the matching routine](src/spotify_comparison.py). Matching requires unique chart, origin and normalized song keys. The script checks the original snapshot date and missing-link count, then compares reloaded predictions to fitted outputs with absolute tolerance 1e-12. The public files omit observations, identifiers, per-row predictions and source captures.

## YouTube video metadata at both levels

The [30 fixed-split comparisons](results/video_comparison.csv) include the 16 earlier configurations and 14 additional model pairs (5 song, 9 byline). Each new [JSON file](models/) starts with video_ and contains one HistGradientBoosting score model and one logistic exit classifier. D uses video_age_days alone. V adds log_video_views. See [coverage](results/video_coverage.csv) for counts before imputation.

Use unambiguous video links published by the chart origin. Compute elapsed days at origin and log(1 + video views) using the 21 November 2026 capture. Average each transformed field across available current songs per chart, origin and printed credit before filling missing fields with training medians. Video views differ from channel totals. The view counts postdate the test period, so these comparisons are retrospective.

Use the comparison environment above. The verification command checks the aggregate grid, model inputs and inference on synthetic rows. Prediction accepts prepared fields in the JSON order, including already transformed counts.

    python src/verify_video.py
    python src/predict.py video_song_hv prepared_songs.csv predictions.csv
    python src/predict.py video_artist_hcsv prepared_artists.csv predictions.csv

To reproduce all 30 pairs in a working copy, supply authorized panels as above. Include video_id and video_publish_date on song rows and youtube_url, youtube_views, youtube_collected_at, youtube_publish_date and youtube_status in the combined Spotify and YouTube capture.

    python src/video_comparison.py song_panel.csv artist_panel.csv combined_capture.csv

This command replaces comparison weights and video results. It checks each reloaded model against its fitted test predictions at absolute tolerance 1e-12. Recomputing empirical metrics requires the restricted inputs.
## History forecasts and independent checks

See the [dataset specification](data/README.md). For Tables 6–10 use [history results](results/history_audit/) and [paired platform contrasts](results/paired_audit/intervals.csv). The primary input H contains four scores and chart indicators. The thumbnail benchmark is a separate experimental condition. The five 13-week blocks end on 23 October 2026 and overlap 12 of the 14 test weeks. The last row of Table 8 is a separate three-week check with parameters fitted once through the issue starting 20 November. All three outcomes were published before collection.

For the history pipeline use Python 3.11 in a separate environment.

    python -m pip install -r requirements-history.txt
    python src/verify_history.py
    python src/synthetic_history.py

[Model inventory](results/history_audit/weights.csv) lists 54 history estimators with their evaluation periods and losses. The fixed H HistGBoost and logistic pair for each level is in spotify_song_h.json and spotify_artist_h.json. The history directory adds nine other fitted score estimators per level and six periods of HistGBoost, logistic and exit Trees per level. The persistence rule has no weights. SVR retains training vectors, so reproduce it locally with the supplied settings. Neural checkpoints are fixed fits, with per-seed rolling metrics in audit_seeds.csv. No rolling neural weights or individual predictions are distributed.

Only load trusted joblib files. Run python src/verify_history.py --trusted-models to check inference. The [input order](models/history/inputs.txt) starts with the four lagged scores followed by ten one-hot chart columns. Call predict for regression and clip below zero. For binary models take the probability of class 1. The [threshold counts](results/history_audit/decisions.csv) and [later checks](results/history_audit/new_decisions.csv) combine both levels. For a risk threshold t, a conflict means the byline risk reaches t while at least one current song risk falls below t.

### Authorized refitting

Use two separate panel directories to keep dates distinct. Replace the three example input paths with authorized captures. Files created under data are ignored.

    python src/build.py initial.csv followup.csv --out data/benchmark
    python src/build.py initial.csv followup.csv weeks49-51.csv --out data/extended
    python src/history_audit.py
    python src/history_audit.py data/extended
    python src/export_history.py data/benchmark data/extended

Use src/paired_audit.py after the enriched panels and linked platform inputs are available. The public weekly sums support loss checks. AP resampling requires private predictions. The table builder src/rebuild_tables.py combines panels with aggregate outputs, including chart_diagnostics.csv and entry_types.csv under data/benchmark for Table 4. Table 2 is a field dictionary. Tables 9 and 10 use the retained per-seed and weekly summaries. The synthetic example checks panel creation, estimation and coherence without any empirical records.
