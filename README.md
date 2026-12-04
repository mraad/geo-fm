# geo-fm

Geographically weighted foundation models. Zero-shot spatial regression and classification with tabular foundation models (TabFM, TabICLv2, Mitra), and Emerging Hot Spot forecasting with time-series foundation models (TimesFM 3.0 / 2.5, Chronos-2), compared with ArcGIS GWR, Forest-based / Gradient Boosted, and Emerging Hot Spot Analysis on the same folds.

New to the project? [Read the illustrated introduction](docs/introduction.md). For more detail, see the [technical overview](docs/overview.md), or [benchmark results](results/p5-comparison.md).

Weights: TabFM and TimesFM 3.0 are non-commercial (research only); TabICLv2 (BSD-3), Mitra, TimesFM 2.5 and Chronos-2 (Apache-2.0) are open.

The spatial training pilot learns seven distance ranges in a frozen TabICLv2 model. The report includes the ArcPy reference scores, residual clustering statistics, and reproduction steps. [Spatial prediction with seven learned distance ranges](results/tobler-ranges-s0/README.md)

Frozen Kumo Large beat ArcPy GWR on all six real datasets for seed zero. Compared with base TabICLv2, it improved the election score and worsened the Clearwater score. [Kumo results and calibration](results/kumo-s0/README.md)

The non-commercial research run compared Google TabFM 1.0 and 1.1 against the same ArcPy reference. Version 1.0 had the lowest election log loss. GWR retained lower log loss than both releases on Clearwater and the synthetic grid. [Weights, licenses, and paired scores](results/noncommercial-s0/README.md) The follow-up run used eight GPU host GPUs for final-layer scale training and frozen controls with validation-based early stopping. [Training report and loss curves](results/tabfm-scales-s0/README.md)

A single TabDPT checkpoint beat ArcPy GWR on 37 of 40 dataset–seed comparisons. Adding a spatial logistic component for binary outcomes raised that to 40 of 40, with 180 of 200 individual folds won. On four external datasets the unchanged candidate won all four pooled scores and 18 of 20 folds. [Development benchmark](results/tabicl-spatial-logit/README.md) · [External test against ArcPy](results/external-tabdpt/README.md)

Learning the binary blend weight inside spatial training folds gave mixed results. The learned blend beat GWR in six of six held-out regions and beat the fixed blend in three. The fixed 90% local weight remains the default. [Weight selection, figures and regional scores](results/nested-blend/README.md)

On California housing, a 25 km spatial correction trained on cross-fitted residuals increased both held-out MAE and residual Moran’s I on both partitions. Frozen TabDPT remains the regression default. [Correction maps and ArcPy comparison](results/california-correction/README.md)




## Parts

| Module | What it does |
| --- | --- |
| `geofm/gwfm.py` | `GWRegressor`, `GWClassifier`: for each location, fit TabFM on its k nearest rows (bisquare weights as row repetitions). Local coefficients from central differences, named like `arcpy.stats.GWR` output. `select_k`: golden search on leave-one-out loss. |
| `geofm/ehsa.py` | Emerging Hot Spot Analysis in NumPy. Matches arcpy 3.8.1 exactly on two saved cubes (`docs/fidelity.md`). |
| `geofm/forecast_ehsa.py` | Forecast future hot spot categories: TimesFM 3.0 quantiles (optionally with the spatial lag as a past-only covariate, or blended with neighbors), sampled paths, EHSA per path, category probabilities. Direct route: `GWClassifier` on lagged Gi* features. Backtests. |
| `geofm/data.py` | Fotheringham 25 x 25 GWR grid and a GW-logistic variant (known coefficients), Georgia, Chicago crime cubes (6 types), seven real datasets (`real()`), spatial block folds. |
| `geofm/bench.py`, `geofm/bench_ehsa.py`, `geofm/bench_wells.py`, `geofm/bench_real.py` | Phase 1 (synthetic, Georgia), Phase 2 (Chicago hot spots), North Sea wells, real datasets. `--model` picks the tabular FM, `--forecaster` the time-series FM. |
| `geofm/compare.py` | All result tables, every method paired against arcpy GWR: `results/p5-comparison.md`. |
| `arcpy/` | Runners for WinVM (ArcGIS Pro): GWR (continuous, binary, count), Forest-based / Gradient Boosted, EHSA. Outputs saved under `results/arcpy/`. |

## Data

- Chicago: City of Chicago Crimes 2001 to present (`ijzp-q8t2`), Socrata API, beat x month counts 2016 to 2024 for burglary, robbery, motor vehicle theft, assault, battery and theft (`data/cache/chicago_<type>_beat_month.csv`, query in `geofm/data.py`), plus beat centroids.
- Georgia: libpysal `examples/georgia/GData_utm.csv`.
- Seven real datasets (Tokyo, Clearwater, Seattle, PM2.5, SDOH, PLACES, 2024 election): sources, licenses and download URLs in `docs/datasets.md`.

## Docs

- `docs/overview.md`: what the project is, foundation models explained, results with figures.
- `docs/literature.md`: fine-tunable open tabular and time-series models, open GWR data, the Phase 5 plan.
- `docs/geofm-literature.md`: review of geospatial foundation models for GWR, classification, hot spots and EHSA.
- `docs/datasets.md`, `docs/fidelity.md` (arcpy matching rules), `docs/blog-post.md` (Blogger draft source).

## Run

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m geofm.bench --out results/phase1-synthetic
.venv/bin/python -m geofm.bench --dataset georgia --out results/phase1-georgia --k-lo 20 --k-hi 140
.venv/bin/python -m geofm.bench_ehsa --out results/phase2-chicago --device mps [--direct] [--crime robbery --origins 12 --forecaster timesfm25]
.venv/bin/python -m geofm.bench_real --group tabicl --out results/p5-real-tabicl   # or --group baselines | tabfm | mitra
.venv/bin/python -m geofm.bench_real --group tabicl --emb lagx --out results/p5-real-tabicl-lagx   # + satclip | pdfm_lite (build: scripts/)
.venv/bin/python -m geofm.bench_real --group tabicl --rate --datasets tokyo --out results/p5-real-tabicl-rate   # counts as rates
.venv/bin/python -m geofm.compare
```

## License

The code is under the [MIT License](LICENSE). The datasets and the pretrained model weights keep their own licenses; see `docs/datasets.md` and the weights note above.
