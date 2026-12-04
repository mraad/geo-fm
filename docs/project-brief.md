# GeoFM: project brief

This page describes the GeoFM project for a technical reader who does not know it.

## Purpose

GeoFM is a research project. It tests if a pretrained foundation model can do the work of the spatial statistics tools in ArcGIS.

A foundation model is trained one time on many tasks. After that, it does not train on your data. You give it rows with known answers as context. It predicts the answer for new rows in one pass.

The ArcGIS tools are the reference. The primary reference is Geographically Weighted Regression (GWR). GWR fits a small weighted model around each location, so each location has its own coefficients.

<img src="img/fm-concept.png" width="560" alt="A classic model trains on one dataset. A foundation model trains one time and then reads your data as context.">

## The three routes

Each route has an ArcGIS reference. The foundation model and the reference use the same test rows.

| Route | Foundation model input | Output | Reference |
| --- | --- | --- | --- |
| Regression and classification | x, y and the explanatory variables | A number or a probability, and local coefficients | GWR, Forest-based, Gradient Boosted |
| Interpolation | x and y only | Water depth at new North Sea wells | Kriging |
| Hot spot forecast | Monthly counts for each location | One of 17 hot spot categories for each location | Emerging Hot Spot Analysis (EHSA) |

<img src="img/project-map.png" width="560" alt="The three routes and the ArcGIS reference for each route.">

## How geography goes into the model

No foundation model in this project has GWR-style local coefficients built in. The project adds geography in these ways:

- **Coordinates as features.** The x and y values are two more columns in the table.
- **Local coefficients from slopes.** The project moves one variable by a small step at each location. The change in the prediction gives the slope. The slopes use the same field names as `arcpy.stats.GWR`.
- **A local estimate for binary targets.** A second model estimates the probability from nearby rows. The final probability is 90% local estimate and 10% foundation model.
- **Neighbor series as covariates.** For the hot spot forecast, the model can also read the average series of the neighbors.

## How the test is fair

- **Spatial block folds.** The project holds out full blocks of the map. A random split puts a test row adjacent to its training rows, and that makes each method look better than it is.
- **Same folds and same seeds.** Each method gets the same training rows and the same test rows.
- **Paired differences.** The project compares each method with ArcPy GWR, seed by seed, with a standard error.

<img src="../results/contiguous-tabdpt/regions.png" width="560" alt="Four maps. Each map divides one dataset into a south band, a middle band and a north band.">

Each color is a region that the project holds out as one group.

## Results

These numbers come from the reports in `results/` and from `docs/overview.md`. Each report gives the datasets, the seeds and the model versions.

### Local coefficients

The synthetic grid has known coefficients. One global foundation model with x and y gives slopes that correlate 0.95 to 0.96 with the GWR coefficients. GWR is nearer to the true values, because the data comes from the GWR model.

A separate foundation model at each location was slow, and its coefficients had much noise. The project does not use it.

<img src="img/coef-maps.png" width="560" alt="Four maps of one coefficient: the true surface, GWR, one global foundation model, and one foundation model for each location.">

### Prediction at held-out locations

- TabICLv2, with no training, has a lower error than ArcPy GWR on 6 of 7 real datasets.
- Tokyo deaths is the exception. A count model is better there.
- One TabDPT checkpoint with the 90% local blend has a lower error than ArcPy GWR on 40 of 40 dataset and seed pairs.
- On four more datasets, the same unchanged method has a lower pooled error on all four. It wins 18 of 20 folds.
- With the large regions shown above, it wins 11 of 12 regions. South California is the exception.

<img src="img/real-data.png" width="560" alt="Change in prediction error against ArcPy GWR on seven real datasets. Left of the line is better than GWR.">

### Error maps

A low mean absolute error is not sufficient. On California housing, TabDPT has a mean absolute error of $53,189 and GWR has $69,677. But the TabDPT errors are more clustered on the map. A correction from nearby training errors made both the mean absolute error and the clustering worse, so the project does not use it.

<img src="../results/external-tabdpt/california-residuals.png" width="560" alt="Two California maps of prediction error, one for GWR and one for TabDPT, with the same dollar scale.">

### Interpolation

The test predicts water depth at wells drilled from 2010, from older wells. A tabular foundation model on coordinates only has an error of 47.4 m. Kriging has 51.0 m.

### Hot spot forecast

The project has its own EHSA in NumPy. It gives the same category as ArcGIS at all 528 locations in the saved cases.

A time-series foundation model forecasts the next 6 months for each Chicago police beat. The project adds the forecast to the cube. Then it runs EHSA again.

- Against "no change", the forecast is more accurate for each of the six crime types, by 0.12 on average.
- Against "same month last year", the gain is small: +0.039 ± 0.013. For assault and battery, there is no gain.

<img src="img/hotspot.png" width="560" alt="Accuracy of the TimesFM 2.5 forecast minus each baseline, for each crime type.">

## Limits

- ArcPy GWR does not refit at a new location. It uses coefficients from nearby training locations.
- A large dataset is a sample of 10,000 rows, so that GWR completes in a practical time.
- The hot spot result is for one city.
- The TabFM weights and the TimesFM 3.0 weights are for non-commercial use only. TabICLv2, Mitra, TimesFM 2.5 and Chronos-2 have open licenses.
- TabDPT inference has the Apache-2.0 license. Its training repository has a different license. See the [model license table](literature.md).
- Read the license of each model before you share results or use its weights.

## Repository structure

| Path | Contents |
| --- | --- |
| `geofm/` | Models, data loaders, spatial folds, EHSA, forecast and benchmark entry points |
| `arcpy/` | Scripts that run the ArcGIS tools on the same folds |
| `tests/` | `unittest` tests. They do not download model weights. |
| `scripts/` | Data preparation and embedding tools |
| `results/` | Inputs, predictions, ArcPy reference outputs, metrics and reports |
| `docs/` | Documentation and figures |

Primary modules in `geofm/`:

| Module | Function |
| --- | --- |
| `gwfm.py` | `GWRegressor`, `GWClassifier` and `GlobalGW`. Local coefficients from central differences. |
| `ehsa.py` | EHSA in NumPy. It agrees with the saved ArcPy cases. |
| `forecast_ehsa.py` | Forecast, sampled paths, EHSA for each path, category probabilities. |
| `data.py` | Synthetic grids, Georgia, Chicago cubes, seven real datasets, spatial block folds. |
| `bench*.py` | One benchmark entry point for each experiment. |
| `compare.py` | Result tables. Each method is paired against ArcPy GWR. |

## How to run the tests

Do these steps from the repository root. The `tabfm` repository and the `timesfm` repository must be adjacent to this repository, because step 2 installs them from `../tabfm` and `../timesfm`.

1. Make the virtual environment.

   ```bash
   uv venv --python 3.11 .venv
   ```

2. Install the packages.

   ```bash
   uv pip install --python .venv/bin/python -e "../tabfm[pytorch]" -e "../timesfm[torch,xreg]" numpy scipy scikit-learn pandas
   ```

3. Run the tests.

   ```bash
   .venv/bin/python -m unittest discover -s tests -v
   ```

## How to run a benchmark

A benchmark can download model weights or data.

1. Select a new output directory under `results/`. This procedure uses `results/my-run`.
2. Run the benchmark.

   ```bash
   .venv/bin/python -m geofm.bench --out results/my-run
   ```

3. Make the result tables for the saved runs. `geofm.compare` reads the saved runs with fixed names under `results/`. It does not read `results/my-run`.

   ```bash
   .venv/bin/python -m geofm.compare
   ```

## More information

- [Plain-language introduction](introduction.md)
- [Technical overview with all results](overview.md)
- [Datasets and licenses](datasets.md)
- [Rules that make the Python EHSA agree with ArcPy](fidelity.md)
