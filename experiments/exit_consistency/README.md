# SoCATS | Linked song and byline exits

The benchmark uses a full printed credit, including collaborators, as one byline. A chart issue is usable only when its required dates are observed. The release date follows the start of the next tracking week. These are next-issue forecasts evaluated retrospectively.

## Chart-only models

- **Trees** fits separate histogram gradient boosting classifiers at the song and byline levels using four historical scores and chart identity.
- **MOVE** predicts exit and the rank distribution conditional on survival. It uses recent score changes and penalizes large rank moves.
- **LIST** adds self-attention across songs on the same chart.
- **JOINT** adds byline pooling and a bounded probability that all current songs exit. It accounts for the chance that another title keeps the byline on the chart.

## Forecast consistency

The same byline cannot leave the chart if any of its current title keys stays. Its estimated exit risk must be at most each member song’s exit risk. Separate histogram gradient boosters broke this rule in 3,860 of 9,007 rolling byline windows and 793 of 1,917 fixed test windows. A least-squares projection corrected all of them without retraining. In a group with one song, the inconsistent pair 0.20 for the title and 0.40 for the byline becomes 0.30 for both. See [project in scoring.py](scoring.py) and the argument in the paper. The projection guarantee covers combined squared error. On the rolling dates song Brier increased by 0.000020 and byline Brier decreased by 0.000477.

| Contrast, first minus second | Combined Brier change, 65 weeks | Paired 95% interval |
| --- | ---: | ---: |
| Projected Trees − Trees | −0.000211 | [−0.000260, −0.000167] |
| Clipped Trees − Projected Trees | −0.000030 | [−0.000346, +0.000284] |
| JOINT − LIST | +0.003758 | [+0.002486, +0.005148] |
| JOINT − Projected Trees | +0.007462 | [+0.005106, +0.010111] |
| Projected MOVE − Projected Trees, exploratory | −0.000260 | [−0.001176, +0.000552] |
| Logistic with thumbnails − logistic with history | +0.000978 | [−0.000203, +0.002213] |

Negative differences favor the first method. JOINT lost against each planned control in all five blocks. Its [development decision](results/decision.json) is negative. Projection is an application of established forecast coherence theory. We found no clear advantage for projected MOVE over projected Trees. The 65 target weeks overlap the original 14 test weeks and cannot serve as independent confirmation. The estimates use the mean of seed-specific losses, one vote per song or byline row. Paired circular block resampling keeps all charts in each week together. Intervals condition on fitted predictions and omit any adjustment for model search.

## Inspect the evidence without a GPU

Use PowerShell from the repository root with Python 3.12. The following check only needs the files in this directory and the analysis dependencies.

```powershell
py -3.12 -m venv work\socats-analysis
$py = ".\work\socats-analysis\Scripts\python.exe"
& $py -m pip install -r experiments\exit_consistency\requirements.txt
& $py -B experiments\exit_consistency\verify.py
```

This verifies the projection on synthetic inputs, hashes the frozen trainer, checks three- and five-seed summaries, reconstructs combined scores from weekly totals, and recomputes the paired intervals and decision. It cannot independently verify individual forecast rows without the private archive.

- [summary.csv](results/summary.csv) contains all scheduled arms and periods. For Table 9 use study `cpu` at epoch 0 or `main` at epoch 48, period `rolling65` and `test`. Trees is `Nonlinear`, Trees with clipping is `ClipNonlinear` and Trees with projection is `PoolNonlinear`. Labels beginning with Pool apply projection after fitting. Bold in Table 9 denotes the best displayed estimate in each column.
- [paired.csv](results/paired.csv) uses metric `brier` for the combined score and block 3 for the primary 10,000 draws, seed 42. Blocks 2, 4 and 6 assess sensitivity. The file includes level-specific scores, point MAE and normalized ranked probability scores where available.
- [weekly.csv](results/weekly.csv) contains additive totals and row counts. [by_seed.csv](results/by_seed.csv) separates the seeds and [five_seeds.csv](results/five_seeds.csv) is the secondary average. Blank entries denote inapplicable metrics. Violation counts in the neural summaries are means over seeds.
- [The original protocol](frozen/PROTOCOL.txt) gives all arms, stopping criteria and data limits. There were 300 main, 180 two-issue, 150 country-exclusion and 216 model-size fits. Seeds 831, 1831 and 2831 at epoch 48 were primary. Extra seeds, earlier checkpoints, projected neural controls and clipping are diagnostics. The interpretation is retrospective because previous analyses used these dates.

## Recreate the private analysis

The five source files under `experiments/outputs/` are level1_songs.csv, level2_credits.csv, multimodal_song.csv, thumbnail_features.csv and clip_embeddings.npz. The preparation step fits PCA and imputation within each training period. Use the same CPU environment as above. Keep the original private GPU ZIP outside version control.

```powershell
& $py -B experiments\exit_consistency\prepare.py
& $py -B work\exit_consistency\check_inputs.py --verify
& $py -B experiments\exit_consistency\analyze.py "D:\path\to\DATAMUSIC_RESULTS.zip"
```

The reference ZIP SHA-256 is `b2a24f5b99c21a0186d62f1c36d33d1d8b2fa0446feb4de76d8e91406087ac7a`. The reader verifies the complete schedule and all 846 prediction file hashes, row indices, model inputs, training-only replacement rates, valid ranks and probabilities. It rejects partial runs and incompatible inputs. Outputs default to `work/exit_consistency/analysis`. The seven hashes in [reference_manifest.json](frozen/reference_manifest.json) cover both arrays, model, training and verification scripts, GPU requirements and protocol. Machine-specific launchers and setup notes are excluded. On unsupported CPUs use `$env:SOCATS_CPU="native"` before preparation. Differences in BLAS or compression can change input hashes. The original ZIP requires matching inputs.

For an optional fresh run, prepare once, use a separate Python 3.12 CUDA environment and keep the work folder intact. The original device was an RTX 5060 Ti. PyTorch and GPU arithmetic may produce differences between runs.

```powershell
py -3.12 -m venv work\socats-cuda
$gpu = ".\work\socats-cuda\Scripts\python.exe"
& $gpu -m pip install -r work\exit_consistency\requirements-school.txt
& $gpu -B work\exit_consistency\check_inputs.py
& $py -B experiments\exit_consistency\analyze.py work\exit_consistency\DATAMUSIC_RESULTS.zip
```

Only the code and aggregate reports accompany this extension. Keep private predictions, generated arrays and raw records within the authorized research workspace.
## Additional analyses for Section 4.5

Use CPython 3.11 and the separate audit environment below. Run from the project root.
The frozen GPU study retains its original requirements and results.

~~~powershell
py -3.11 -m venv work/audit-env
$python = ".\work\audit-env\Scripts\python.exe"
& $python -m pip install -r experiments/exit_consistency/requirements-audit.txt
& $python experiments/exit_consistency/verify_cpu.py
~~~

Aggregate verification uses the supplied CSVs. It reconstructs sample means, standard deviations,
paired seed differences and bootstrap intervals. It cannot verify the provenance of individual predictions.
To refit, authorized researchers need level1_songs.csv and level2_credits.csv under experiments/outputs.
Keep both files private. The scripts below regenerate aggregate outputs in results/ and Figure 5
in work/exit_consistency/bins.png. The CPU ablation takes the longest. Adjust workers for available memory.

~~~powershell
& $python experiments/exit_consistency/portfolio_control.py
& $python experiments/exit_consistency/calibration_audit.py
& $python experiments/exit_consistency/ablation_cpu.py --workers 6
& $python experiments/exit_consistency/verify_cpu.py
~~~

### JOINT ablation on 4,157 test rows

The five seeds are 831, 1831, 2831, 3831 and 4831. Each seed resets PyTorch before each fit.
All fits use the first 599 training issues, skip validation and score the same 14 test weeks
(2,240 songs and 1,917 bylines). The first 48 epochs are run in full, with no model selection.
We use one CPU thread per worker, width 64, two four-head attention blocks, 0.10 MLP dropout,
16 charts per batch, gradient norm clipping at 1 and AdamW with weight decay 0.01.
Cosine learning rate decay runs from 0.0015 to 0.0001.
Loss sums the mean song and byline exit cross-entropies, twice the byline MAE,
three times normalized song RPS, 0.20 times song rank negative log likelihood
and 0.25 times the all-gone cross-entropy. See frozen/model.py and frozen/train.py.

Each intervention changes one component. noPool zeroes the residual byline update,
noAux removes the all-gone loss, noBounds uses the raw sigmoid for the all-gone risk
and noRescue sets the replacement frequency to zero. The latter two retain all other heads.
cpu_ablation.csv stores one Brier per fit. cpu_summary.csv reports unweighted means,
sample SD across seeds, mean difference from full and the number of lower-loss seeds.
Seed variability describes optimization on a shared test set.

### Product baseline and uncertainty

For each training cutoff, let n count byline windows with no surviving origin song
and k count those retaining the byline. Estimate r=(k+0.5)/(n+1). Keep the song
probabilities from Trees and set byline risk to (1-r) times their product.
Conditional independence is a working assumption. The same cutoff applies to fitting
Trees and estimating r. A fixed fit through 1 May 2026 scores 7 August through
6 November. The five rolling fits use all targets before the start of their block.
Recomputed projected-tree weekly scores must match weekly.csv before output.

product_weekly.csv supplies aggregate losses and training rates. block_sensitivity.csv
contains 10,000 paired circular draws (seed 42) for each period, contrast and length.
Intervals use the 2.5th and 97.5th percentiles, conditional on the fitted models.
Table 9 retains its eight original contrasts with tail probabilities 0.025/8 and 1-0.025/8.
The Product and JOINT ablation comparisons are exploratory and outside that family.
