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

The [checkpoint verification results](results/model_verification.csv) report MAE, Brier score and average precision on validation, test and follow-up observations. These files contain aggregate results. Individual observations, embeddings and predictions remain private. Other model comparisons and rolling-window fits are reported in the [benchmark results](results/benchmark_metrics.csv).
