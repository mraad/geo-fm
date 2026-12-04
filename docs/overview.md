# GeoFM: can foundation models do geographic analysis?

GeoFM is a research project. It asks one question: can the new "foundation models" for tables and time series do the work of classic spatial statistics tools, such as Geographically Weighted Regression (GWR) and Emerging Hot Spot Analysis in ArcGIS?

The project tests pretrained models on geographic data. It also trains seven distance ranges in a frozen TabICLv2 model. Each comparison uses the same test locations for the model and the ArcGIS reference. [Spatial prediction with seven learned distance ranges](../results/tobler-ranges-s0/README.md)

## Part 1: What is a foundation model?

A classic machine learning model is trained for one dataset. You collect rows with known answers, train for minutes or hours, and get a model that only knows that dataset.

A foundation model is trained once, in advance, on a very large number of tasks. After that, it does not need training. You give it your data as context, and it predicts in one pass. This is called in-context learning. It is the same idea as giving a large language model a few examples in a prompt.

![Classic model against foundation model, and the three kinds of context](img/fm-concept.png)

### Tabular foundation models

A tabular model works on a spreadsheet-like table: rows are records and columns are features. You hand it the training rows (features plus the known answer) and the new rows (features only). It returns a prediction for each new row, for regression (a number) or classification (a class and its probability).

These models are pretrained on millions of synthetic tables made from random causal processes. They learn how tables "usually behave", so they work well on small and medium datasets without tuning.

Models used here:

- **TabFM** (Google). Strong, but its weights are for non-commercial use only.
- **TabICLv2** (Inria). Open weights (BSD-3), and it ships code to pretrain and fine-tune.
- **Mitra** (Amazon). Open weights (Apache 2.0).

### Temporal (time-series) foundation models

A time-series model reads the history of a series and forecasts the next steps. It returns a range (quantiles), not only one number, so you also get the uncertainty. Some models also accept covariates, other series that help the forecast.

They are pretrained on large collections of real and synthetic series (sales, traffic, weather and more), so they forecast a new series with no training.

Models used here:

- **TimesFM 3.0** (Google, non-commercial weights) and **TimesFM 2.5** (Apache 2.0).
- **Chronos-2** (Amazon, Apache 2.0). It accepts covariates from related series.

### Spatial: there is no "spatial foundation model" yet

There is no widely used foundation model that understands geography the way GWR does. In GWR, the relation between variables can change from place to place: for example, the effect of income on house price can be stronger in one city than in another. GWR fits a small weighted model around every location, so each place gets its own coefficients.

This project makes the tabular and time-series models spatial in simple ways:

- **Coordinates as features.** Add x and y as two more columns. The model can then learn that nearby rows behave alike.
- **Neighbors as context.** Give the model only the rows near a location, weighted by distance, the way GWR does.
- **Neighbor series as covariates.** When forecasting one map cell, also give the model the average of its neighbors' series.

The literature review (`docs/literature.md`) found no published work that puts GWR-style local coefficients inside a foundation model. That is the gap this project explores.

## Part 2: The ArcGIS tools used as the reference

- **GWR** (Geographically Weighted Regression): local regression with a coefficient for each place. It has continuous, binary (yes/no) and count models.
- **Forest-based and Gradient Boosted Classification and Regression**: random forest and gradient-boosting models in ArcGIS.
- **Emerging Hot Spot Analysis**: finds hot and cold spots in a space-time cube and labels each location with one of 17 trend categories, such as "new hot spot" or "intensifying hot spot".
- **Kriging and IDW**: classic interpolation of a value between measured points.

The range-only pilot uses saved GWR predictions from ArcGIS Pro 3.8.1. ArcGIS Pro 3.7.3 on Windows computed the residual clustering statistics. The saved outputs support comparison without a new ArcGIS run.

A version smoke test reproduced all 12 Kumo and GWR residual diagnostics on WinVM with ArcGIS Pro 3.8.1. Fresh GWR fits on 3.7.3 and 3.8.1 gave identical continuous predictions and a maximum binary probability difference of 5.11 × 10⁻¹⁵. [ArcPy version smoke test](../results/arcgis-version-smoke/README.md)

## Part 3: What the project does

There are three routes. Each one has an ArcGIS reference, and both sides use the same test splits.

![The three routes and their ArcGIS references](img/project-map.png)

1. **Regression and classification.** A tabular foundation model reads x, y and the explanatory variables. It predicts the target, and it also gives local coefficients: at each place, the slope of the model when one variable moves a little. These slopes use the same field names as arcpy GWR, so the maps compare one to one.
2. **Interpolation.** A tabular foundation model reads only x and y and predicts water depth at new North Sea wells. The reference is kriging.
3. **Hot spot forecasting.** Emerging Hot Spot Analysis was rewritten in Python and checked against ArcGIS: all 528 locations get the same category. A time-series model then forecasts each location's next months. The forecast is added to the cube and the analysis runs again, which gives a forecast hot spot map. Many sampled forecasts give a probability for each category.

### How the tests are fair

- **Spatial block folds.** The map is cut into blocks, and whole blocks are held out for testing. Random splits would put a test point right next to its training neighbors and make every method look better than it is.
- **Same folds, same seeds.** Every method sees exactly the same training and test points, five times with different block layouts.
- **Paired differences.** Each method is compared with arcpy GWR seed by seed, with a standard error.

## Part 4: Results

### Local coefficients

On a synthetic grid where the true coefficients are known, one global foundation model with x and y draws almost the same coefficient surface as GWR. The correlation of its slopes with GWR's is 0.95 to 0.96. GWR is still a bit closer to the truth, which is expected, because the data comes from GWR's own model.

![X2 coefficient at 625 places. Left to right: the true surface, GWR, slopes of one global foundation model, and one foundation model per place](img/coef-maps.png)

The fourth map shows an idea that failed. Running a separate foundation model at every place, on its nearest rows, was slow and gave noisy coefficients. One global model is better.

### Prediction on real data

Seven open real datasets were added, each in its own task: counts, yes/no outcomes and continuous values. The chart shows how much each method changes the prediction error against arcpy GWR. Left of the line is better than GWR.

![Change in prediction error against arcpy GWR on seven real datasets](img/real-data.png)

- The open TabICLv2 model beats arcpy GWR on 6 of the 7 datasets, with no training and no bandwidth search. TabFM and Mitra give similar results.
- **Tokyo deaths is the exception.** Deaths are mostly set by the expected number of deaths, and a count (Poisson) model handles that better. There, even a simple global count model ties GWR.
- **Asking for a rate instead of a count closes most of the Tokyo gap, but not all of it.** When the model predicts deaths divided by expected deaths, and the answer is multiplied back, TabICLv2's extra error over GWR falls from +0.55 to +0.17 (Poisson deviance; TabFM +0.15, Mitra +0.23). That is still about 5 standard errors behind GWR and the simple count model. So most of the loss came from how the target was set up. The rest is likely the small sample (262 wards) and a relation that a log-linear count model already describes well.
- **PM2.5 and the 2024 vote expose GWR problems.** On PM2.5, local fits at sparse stations become unstable, and even a global linear model halves GWR's error. On the vote, 85% of counties voted Republican, so some neighborhoods contain only one class. arcpy GWR only ran with very large neighborhoods, and it then did worse than a global model.
- **Pretrained location embeddings did not help.** Two kinds were added as 16 extra columns for TabICLv2. **SatCLIP** (Microsoft, learned from satellite images, MIT license) changed the error by −1.1% to +2.9% on the four sets with longitude and latitude, never by two standard errors in the good direction. **pdfm_lite** (a small graph autoencoder in the style of Google's Population Dynamics model, trained here on each dataset's own covariates and neighbors) was worse on three sets (Seattle +4.0%, county obesity +2.2%, Tokyo +6.1%) and no better elsewhere. A plain control, the average covariates of the 8 nearest locations, did best: −1.5% on tract poverty and the vote, −2.3% on Seattle and −8.4% on Tokyo. The likely reasons: x and y already tell the model where a row is, SatCLIP's resolution is coarse for counties and tracts, and pdfm_lite can only re-encode covariates the model already sees. Google's real PDFM adds outside signals (searches, busyness, weather); it needs an access request and is not tested.
- **Outside data about each county helped, most of all on the vote.** 24 columns from public county tables were added: business mix (fast food, bars, gyms, grocery stores and more, from Census County Business Patterns), urban share and density, the USDA rural-urban code, natural amenities and food access. None comes from the obesity or election sources. On the vote, the error fell by about 20% for every method that could use them: TabFM 0.230 → 0.181, TabICLv2 0.247 → 0.195, arcpy Forest-based 0.342 → 0.273, and the global linear model 0.391 → 0.315 (log loss). On obesity the gain was smaller: TabICLv2 −4.5%, TabFM −3.0%, Forest-based −4.3%. The foundation models stay best, and the gap to GWR grows.
- **GWR could not use the outside data well.** GWR fits a full model in every neighborhood, so 24 more columns is too many. Reduced to 5 principal components, they helped arcpy GWR on obesity (2.859 → 2.759) but hurt it on the vote (0.635 → 0.723). With all 24 columns, arcpy GWR became unstable on obesity (3.21 ± 0.25), and on the vote ArcGIS Pro 3.8.1 crashed: the Python process stopped inside Esri's GWR search. ArcGIS Pro 3.7.3 fits the same data (log loss 0.691, no better than plain GWR at 0.635), so the crash looks like a 3.8.1 defect; a report with a reproduction is in `reports/esri-gwr-crash/`.
- **gwr-cuda was fixed to refuse the same neighborhoods as arcpy.** gwr-cuda is the project's GPU copy of arcpy GWR. On yes/no and count data it now stops with arcpy's error 110242 when a neighborhood holds one class, and its bandwidth search then starts from the same floor as arcpy. Its vote error fell from 0.409 to 0.380. Small differences between the CPU and GPU runs remain where local fits diverge; they come from rounding and are documented in gwr-cuda.
- ArcGIS Forest-based is the strongest ArcGIS tool on these sets. It is best on PM2.5 and behind the best foundation model on the other six.

On the synthetic grid and on Georgia counties, TabICLv2 beats arcpy GWR in three of four cases and ties the fourth (synthetic yes/no, where the data comes from GWR's own logistic model). For example, it lowers the synthetic regression error from 0.946 to 0.682.

### North Sea wells

For water depth at wells drilled from 2010, predicted from older wells, a tabular model on coordinates alone (47.4 m error) beat kriging (51.0 m). TabICLv2 is about the same (47.7 m). Mitra did poorly here (105.8 m).

### Hot spot forecasting

The test uses six Chicago crime types (burglary, robbery, motor vehicle theft, assault, battery and theft) over about 275 police beats, 2016 to 2024. At each of 12 forecast origins, the last 6 months are held out. The forecast route predicts the hot spot category of every beat, and the result is compared with the analysis on the real data.

Two simple baselines matter here. "Persistence" assumes nothing changes. "Seasonal naive" assumes each month repeats the same month of last year.

![TimesFM 2.5 accuracy minus each baseline, per crime type](img/hotspot.png)

- Against persistence, the forecast wins on every crime type, by 0.12 on average across all types.
- Against seasonal naive, the gain is smaller: +0.039 ± 0.013 pooled. It is clear for motor vehicle theft, theft and burglary, and it disappears for assault and battery. Those two crimes follow the calendar so closely that last year's same month is already a strong forecast.
- The open TimesFM 2.5 is as good as TimesFM 3.0 (+0.036 against seasonal naive). Chronos-2 is a little lower (+0.030). Giving the model its neighbors' average series as a covariate adds about +0.017 more accuracy for Chronos-2 and TimesFM 3.0 (TimesFM 2.5 cannot take past-only covariates). Blending neighbor forecasts adds nothing.

## Part 5: Things to know

- **A local model at each place did not work.** One global model with coordinates, with slopes taken as local coefficients, did.
- **Counts are still a gap, but a smaller one.** A count-specific GWR still wins on Tokyo mortality. Giving the foundation model a rate (count ÷ expected) instead of the raw count removes about two thirds of the gap.
- **arcpy GWR does not refit at new points.** For prediction at a new location, it reuses coefficients from nearby training points. A true local refit is more accurate on some data. The project reports arcpy's own numbers, because that is the tool people use.
- **Read the defaults.** Amazon's Mitra wrapper fine-tunes for 50 steps on every fit unless told not to. The results here use true zero-shot Mitra.
- **Licenses matter.** TabFM and TimesFM 3.0 weights are non-commercial, so those results are research only. TabICLv2, Mitra, TimesFM 2.5 and Chronos-2 are open and give similar results.
- **Limits.** Large sets are a 10,000-row sample so that GWR runs in reasonable time. The hot spot result covers one city (six crime types, 12 origins); the pooled standard error treats the origins as independent, which overstates certainty.

## Part 6: What comes next

The recommended path (Phase 5):

1. Done: test the open models zero-shot against arcpy.
2. Done: add more real datasets.
3. In progress: cheap adaptations. Done: a rate target for counts (helps, still behind GWR); location embeddings (SatCLIP and pdfm_lite: no gain; neighbor-mean covariates: small gain); outside county data (about −20% error on the vote, −3% to −5% on obesity). Untested: Google's PDFM, which needs an access request, and Esri Living Atlas layers, which need a working ArcGIS token. Later: attention that favors nearby points and light fine-tuning on nearest-neighbor context.
4. Later: continue pretraining TabICLv2 on synthetic GWR-type data, with a training signal on the local coefficients.
5. Keep a trained model only if it beats zero-shot TabICLv2 and GWR on held-out real data.

## Where to look in the project

- `geofm/` holds the Python code: data loaders, the GW foundation-model wrappers, the hot spot analysis and forecast, and the benchmarks.
- `arcpy/` holds the scripts that run the ArcGIS tools on the same test splits.
- `results/p5-comparison.md` has every result table. `docs/datasets.md` lists the data sources and licenses. `docs/fidelity.md` records how the Python hot spot analysis matches ArcGIS.
- The figures on this page come from `docs/build_overview_figs.py`, which reads the saved results.
