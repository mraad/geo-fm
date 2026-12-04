# Spatial TabICLv2 pilot

The combined spatial prior and distance penalty improved held-out log loss on both binary datasets and MAE on one of four regression datasets. The advancement criterion required a majority in each task. Keep the original checkpoint as the default.

| Dataset | Metric | Base | Spatial prior | Distance only | Both | ArcGIS GWR |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Clearwater landslides | Log loss | .5786 | .5730 | .5750 | .5735 | .5935 |
| County election | Log loss | .2441 | .2466 | .2415 | .2429 | 1.7910 |
| PLACES obesity | MAE | 2.0590 | 2.0537 | 2.0501 | 2.0452 | 2.2097 |
| PM2.5 | MAE | 6.3584 | 6.3384 | 6.5983 | 6.5750 | 13.9086 |
| SDOH poverty | MAE | 3.8394 | 3.8423 | 3.9082 | 3.8981 | 5.1171 |
| Seattle housing | MAE | .06728 | .06692 | .06784 | .06760 | .07480 |

All comparisons use seed 0 and the five existing spatial folds. Lower scores are better. Dataset scores pool held-out rows. See `scores.csv` for paired fold scores, `evaluation/` for predictions and diagnostics, and `moran/` for ArcGIS residual statistics. The shared case files store planar coordinates in kilometers. The model multiplies them by 1,000. The ArcGIS scoring script uses the same translated planar meter grid as the GWR runner.

ArcGIS Pro 3.7.3 on `win-workstation` computed Global Moran’s I with one eight-nearest-neighbor matrix per dataset. The combined model reduced residual autocorrelation on election, PLACES, and PM2.5, and increased it on Clearwater, SDOH, and Seattle. PLACES showed the largest decrease, from .348 to .308. Every combined-model residual field still exhibited significant positive autocorrelation at p < .001.

## Training and interpretation

Each task started from its public February 2026 TabICLv2 checkpoint. Only the final in-context attention block was fine-tuned. The distance variants also learned a positive range per local head, with one unrestricted head. Ranges are shared across maps. Attention to the actual context can vary by dataset. The base uses the original weights through the same single-pass preprocessing and prediction path as the three adaptations. This differs from the repository's separate ensembled TabICL benchmark.

Each adaptation ran 128 optimizer updates. The spatial prior used 32 maps per process. Each map had 144 reference points and 48 withheld points in a contiguous strip. The distance-only control used TabICL's MLP structural causal prior and independent coordinates. Checkpoint selection used eight fixed validation maps. The real datasets were used only after checkpoint selection.

On the independent synthetic grid, the combined model recovered 99.92% of regression slope signs and 98.96% of binary slope signs. The base recovered 99.76% and 98.96%. The grid has mostly positive slopes, so these figures establish little about coefficient magnitude. On the spatial-null regression case, shuffling coordinates changed the combined model's predictions by .062 on average, compared with .065 for the base. Each null diagnostic uses a single generated map.

## ArcPy comparison for future runs

Use ArcGIS Pro via ArcPy as the reference implementation. For each new model, score its predictions and ArcPy GWR predictions against the observed outcomes on exactly the same held-out rows. Match the case digest, predictors, coordinates, row IDs, and folds. Reuse matching saved ArcPy outputs or generate a fresh reference case on `win-workstation`. Record the ArcGIS Pro version and tool settings.

Report both scores and their difference (model minus ArcPy) per dataset and fold. For MAE and binary log loss, a negative difference favors the model and a positive difference favors ArcPy. Report ties and losses alongside wins. For spatial-statistic fidelity, compare the statistic directly with ArcPy using the same input field and spatial weights. Identify each ArcGIS tool separately and mark missing comparisons as unmeasured.

## Reproduction

Use `gpu-host` as the primary training host and `gpu-host-2` for overflow. On `gpu-host`, run the examples from the project directory after `source env/bin/activate` and `export HF_HOME="$PWD/hf"`. Assign each independent job a GPU with `CUDA_VISIBLE_DEVICES` (0 through 7). The original pilot scores below the repository's `results/tobler-s0/` directory were produced on `gpu-host-2`.

Use Python 3.12 with CUDA PyTorch, `tabicl==2.2.1`, pandas, and xgboost. Run from the repository root. The six trained checkpoints (8.6 MB each) are not in this repository; train them with the second command, then point `--checkpoints` at that directory. They contain updated parameters and require the named upstream base weights. The example evaluates the saved regression adapter on PLACES.

```sh
python -m geofm.bench_tobler --task continuous --variant both \
  --checkpoints results/tobler-s0/checkpoints --out /tmp/tobler-eval \
  results/arcpy_cases/places_continuous_s0.csv
python -m geofm.tobler --task continuous --variant both --steps 128 \
  --out /tmp/tobler-checkpoints/continuous-both.pt
```

Repeat with `binary` and with variants `prior` or `distance` to train the controls. Evaluation also accepts `base`. GWR predictions come from the saved ArcGIS cases introduced together with their source CSVs in commit `762fa6d`. The case digest and row/fold join identify each comparison. To reproduce Moran's I, stage the four evaluation directories and a sibling `gwr/` containing the original GWR predictions named after each case. Run ArcGIS Pro Python on Windows.

```text
python arcpy/tobler_moran.py CASE.csv STAGED_PREDICTIONS OUTPUT.json
```
