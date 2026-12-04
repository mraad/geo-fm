# Can a foundation model do GWR? TabFM, TimesFM and Emerging Hot Spot Analysis against ArcGIS

Geographically Weighted Regression (GWR) is one of my favorite tools in ArcGIS. It answers a question that a global model cannot: does the relationship between X and y change from place to place? It gives you a coefficient for every location, and a map of those coefficients often tells the story better than the prediction itself.

Google recently released two foundation models that I wanted to try on that problem. [TabFM](https://github.com/google-research/tabfm) is a tabular model that learns in context. You give it the training rows and it predicts the test rows in one forward pass, with no training. [TimesFM](https://github.com/google-research/timesfm) does the same for time series. So the question was simple: can a tabular foundation model replace GWR? And can a time-series foundation model add a forecast to Emerging Hot Spot Analysis, the temporal tool in ArcGIS?

I tested both against ArcGIS on the same data and the same folds. Here is what I found.

## What I compared

There are three routes, and each one has an ArcGIS reference:

- **Spatial regression and classification.** TabFM against `arcpy.stats.GWR` (continuous and binary) and against Forest-based and Boosted Classification and Regression. All three ArcGIS tools ran in ArcGIS Pro 3.8.1 in a Parallels VM, on the same folds as the foundation models.
- **Spatial interpolation.** TabFM against nearest neighbor, IDW and ordinary kriging on North Sea well water depths.
- **Hot spot forecasting.** I rewrote Emerging Hot Spot Analysis in NumPy and checked it against arcpy. Then TimesFM forecasts each location, the forecast is added to the cube, and the analysis runs again. Many sampled forecasts give a probability for each hot spot category.

The data:

- the classic synthetic GWR grid from Fotheringham et al. (2017): 625 cells with known coefficient surfaces
- Georgia county education data (159 counties), the standard mgwr sample
- 5,817 North Sea wells
- Chicago burglary counts: 273 police beats over 108 months (2016–2024)

All scores are out of sample, on spatial block folds. Random folds leak neighbors into the test set and make every spatial method look better than it is.

## A local model at each place does not work. One global model does.

My first idea was the obvious "GWR FM": give TabFM a different context at each location, made of the nearest rows and weighted with the GWR bisquare kernel. It is GWR with the weighted least squares replaced by in-context learning.

It lost. It was worse than GWR, slow (one 1.2-billion-parameter forward pass for each location), and its coefficient maps were noisy.

What worked was much simpler. Fit **one** TabFM model on x, y and the explanatory variables. To get local coefficients, take the slope of that model at each place: move one variable by a small step and look at how the prediction changes. I named the output fields like arcpy GWR (`PREDICTED`, `INTRCPT`, `C_X1`, ...) so the maps line up one to one.

<img src="data:image/png;base64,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" width="640" alt="Four maps of the X2 coefficient on a 25 by 25 grid: the true surface, GWR, global TabFM slopes, and local TabFM">

*The X2 coefficient at 625 places. Left to right: the true surface (1 to 5), GWR (error 0.27), global TabFM slopes (error 0.32), local TabFM (error 0.84).*

The global model draws nearly the same surface as GWR (correlation 0.95–0.96 for the slopes). GWR still recovers the coefficients a bit better. That makes sense: the data comes from GWR's own model.

Prediction scores, as the mean of 5 seeds ± one standard error (lower is better). Every method uses the same folds:

| Case | arcpy GWR | TabFM, global, x and y | Forest-based | Gradient Boosted |
|---|---|---|---|---|
| Synthetic regression (RMSE) | 0.946 ± 0.034 | **0.678 ± 0.011** | 1.824 ± 0.011 | 1.412 ± 0.021 |
| Synthetic binary (log loss) | **0.356 ± 0.005** | 0.363 ± 0.007 | 0.529 ± 0.012 | 0.524 ± 0.018 |
| Georgia regression (RMSE) | 3.652 ± 0.031 | 3.605 ± 0.035 | 3.972 ± 0.026 | 4.122 ± 0.106 |
| Georgia binary (log loss) | 0.533 ± 0.006 | **0.502 ± 0.002** | 0.583 ± 0.011 | 0.635 ± 0.022 |

Paired against arcpy GWR on each seed, TabFM wins synthetic regression (−0.268 ± 0.032) and Georgia binary (−0.031 ± 0.004). arcpy GWR wins synthetic binary (+0.007 ± 0.003), where the data comes from GWR's own logistic model. Georgia regression is a tie. Forest-based and Gradient Boosted were behind on every case.

One surprise along the way. When arcpy GWR predicts at a new location, it does not fit a new local model there. Its bandwidth and its coefficients at the training points match my own GWR exactly. But at a new point, its coefficients are close to a weighted average of the coefficients of the nearest training points. A true refit at each new point is more accurate (synthetic regression 0.824 instead of 0.946). I report arcpy's own numbers, because that is the tool people use.

## North Sea wells: TabFM against kriging

For water depth at new wells, TabFM on coordinates alone beat kriging. One detail matters: sidetracks share a surface location with an earlier well. If you keep them, a later well sits right on top of a known one and every method looks great. I kept only the first well at each location.

| Method | Wells from 2010, from older wells (RMSE, m) | 5 spatial block folds (RMSE, m) |
|---|---|---|
| Nearest well | 58.2 | 140.2 |
| IDW | 73.6 | 170.4 |
| Kriging, exponential | 51.0 | 150.7 |
| TabFM, x and y | **47.4** | 142.9 |
| TabFM, x, y and country | 48.4 | **138.2** |

The block folds are hard for everyone, because a whole region is held out. There, the nearest well is almost as good as TabFM. This is one split each, so there is no error bar.

## Emerging Hot Spot Analysis in NumPy, equal to arcpy

Before forecasting hot spots, I needed an Emerging Hot Spot Analysis I could run thousands of times. I wrote it in NumPy (Gi\* with a space-time neighborhood, FDR, Mann-Kendall, the 17 categories) and compared it with `EmergingHotSpotAnalysis` in ArcGIS Pro 3.8.1 on two test cubes. Every Gi\* z-score, every bin, every trend and all 528 location categories are equal.

Getting there needed three rules that the Esri help does not state. I found them by building edge cases and asking arcpy:

1. A bin counts as hot or cold at 90 % confidence.
2. The "90 % of the time steps" rule is strict. A location that is hot in exactly 18 of 20 steps is not Persistent.
3. The trend is significant at p < 0.10.

## Forecasting the next hot spot category

At each of 8 origins I held out 6 months of Chicago burglary data and predicted the hot spot category of every beat, then compared it with the analysis on the real data (higher is better):

| Method | Category accuracy |
|---|---|
| Persistence (no change) | 0.668 ± 0.042 |
| Seasonal naive | 0.642 ± 0.054 |
| TimesFM | 0.723 ± 0.037 |
| **TimesFM + the neighbors' series as a covariate** | **0.730 ± 0.033** |
| TimesFM + neighbor blend | 0.723 ± 0.039 |
| TabFM, classifying the category directly | 0.602 ± 0.052 |

TimesFM is better than "nothing changes" by +0.062 ± 0.048. That is less than two standard errors, so I do not claim it yet. More origins and more crime types will settle it. Forecasting the counts and then running the analysis works better than classifying the category directly.

## The catch: the licenses

The code of both projects is Apache 2.0. The pretrained weights are not: TabFM v1.0 and TimesFM 3.0 weights are licensed for non-commercial use only. TimesFM up to 2.5 is still Apache 2.0. A fine-tuned model inherits the restriction, so everything above is research only.

There are open alternatives you can fine-tune:

- [TabICLv2](https://github.com/soda-inria/tabicl) from Inria: BSD-3 code and weights, regression and classification, and it ships its pretraining and fine-tuning code
- [Mitra](https://huggingface.co/autogluon/mitra-regressor) from Amazon: Apache 2.0, 72M parameters, fine-tuning through AutoGluon
- TimesFM 2.5 and [Chronos-2](https://arxiv.org/abs/2510.15821): Apache 2.0, both take covariates

The literature also points to the next step. [LoCalPFN](https://arxiv.org/abs/2406.05207) uses the nearest neighbors as the context and then fine-tunes. That is my failed local idea, with training added, and it worked on 95 datasets. [TabPFN-GSA](https://doi.org/10.1080/13658816.2026.2691066) focuses attention on nearby points without changing any weights. I found no published work that trains an open tabular model to output GWR-style local coefficients, so that gap is still open.

My plan, in order:

1. Run the same tests with the open models, zero-shot. (Done, see below.)
2. Add more real datasets. mgwr ships Tokyo mortality (count) and Clearwater landslides (binary) with reference GWR results, so the binary and count models can be checked without arcpy too.
3. Try the cheap adaptations: local attention, kriging features, and light fine-tuning.
4. Only then, pretrain on a mix of synthetic GWR-type processes, with a loss on the local slopes.

## The open models, zero-shot

I ran the same tests with the open models on three NVIDIA DGX Spark boxes. Same folds, same seeds, same origins. Paired against arcpy GWR (negative is better):

| Case | TabFM v1 | TabICLv2 (BSD-3) | Mitra (Apache 2.0) |
|---|---|---|---|
| Synthetic regression (RMSE) | −0.268 ± 0.032 | −0.263 ± 0.035 | −0.147 ± 0.033 |
| Synthetic binary (log loss) | +0.007 ± 0.003 | +0.002 ± 0.003 | +0.008 ± 0.003 |
| Georgia regression (RMSE) | −0.046 ± 0.047 | −0.120 ± 0.030 | −0.202 ± 0.039 |
| Georgia binary (log loss) | −0.031 ± 0.004 | −0.016 ± 0.003 | −0.027 ± 0.002 |

TabICLv2 beats arcpy GWR in three cases and ties the fourth. That is as good as TabFM, with weights you can use and fine-tune. On the North Sea wells, TabICLv2 is about equal to TabFM (47.7 m on new wells, 131.4 m on block folds). Mitra fell well behind kriging there (105.8 m).

One trap: AutoGluon's Mitra wrapper fine-tunes for 50 steps on every fit unless you pass `fine_tune=False`. All Mitra numbers here are true zero-shot.

For hot spot forecasting, TimesFM 2.5 (Apache 2.0) gave 0.721 ± 0.032 accuracy on burglary, almost the same as TimesFM 3.0 (0.723). Chronos-2 gave 0.698.

Then I widened the test: six crime types (burglary, robbery, motor vehicle theft, assault, battery, theft) and 12 forecast origins each. I also added a second baseline, seasonal naive: each month repeats the same month last year. Forecast accuracy minus each baseline (paired by origin):

| Crime type | vs persistence | vs seasonal naive |
|---|---|---|
| Burglary | +0.058 ± 0.031 | +0.054 ± 0.026 |
| Robbery | +0.070 ± 0.026 | +0.039 ± 0.030 |
| Motor vehicle theft | +0.091 ± 0.033 | +0.120 ± 0.041 |
| Assault | +0.187 ± 0.034 | −0.021 ± 0.025 |
| Battery | +0.220 ± 0.037 | −0.018 ± 0.027 |
| Theft | +0.095 ± 0.021 | +0.061 ± 0.024 |
| All six, pooled | +0.120 ± 0.014 | +0.039 ± 0.013 |

(TimesFM 2.5. TimesFM 3.0 is the same within noise, Chronos-2 slightly lower. Feeding the neighbors' average series as a covariate adds about +0.017 for Chronos-2 and TimesFM 3.0; TimesFM 2.5 cannot take past-only covariates.) The forecast beats "nothing changes" everywhere, but the big wins on assault and battery are just seasonality: last year's same month already gets them. Against the seasonal baseline the gain is real but modest, and it is clearest for property crime.

## Seven more real datasets

Synthetic data and one Georgia table do not make a case, so I added seven open datasets, each in its own task: Tokyo mortality (count) and Clearwater landslides (binary) from the mgwr test data; Seattle house prices, PM2.5 stations in China and US census-tract poverty from the GeoAggregator benchmark; and two county sets, CDC PLACES obesity and the 2024 presidential result (binary). arcpy GWR, Forest-based and Gradient Boosted ran on the same folds. Difference from arcpy GWR, 5 seeds (negative is better):

| Dataset (metric) | arcpy GWR | TabFM v1 | TabICLv2 | Mitra | Best arcpy ML |
|---|---|---|---|---|---|
| Tokyo deaths (Poisson deviance) | 1.643 | +0.692 ± 0.278 | +0.552 ± 0.182 | +0.997 ± 0.097 | +14.7 (Boosted) |
| Clearwater landslides (log loss) | 0.619 | −0.028 ± 0.015 | −0.050 ± 0.009 | −0.052 ± 0.009 | +0.137 (Forest) |
| Seattle house prices (RMSE) | 0.098 | −0.003 ± 0.001 | −0.010 ± 0.001 | −0.009 ± 0.001 | +0.000 (Forest) |
| PM2.5 (RMSE) | 18.5 | −9.57 ± 1.63 | −9.45 ± 1.69 | −9.53 ± 1.59 | −9.60 (Forest) |
| Tract poverty (RMSE) | 7.39 | −1.49 ± 0.01 | −1.77 ± 0.03 | −1.61 ± 0.02 | −1.41 (Forest) |
| County obesity (RMSE) | 2.86 | −0.28 ± 0.02 | −0.22 ± 0.02 | −0.12 ± 0.02 | −0.06 (Forest) |
| County 2024 vote (log loss) | 0.635 | −0.406 ± 0.021 | −0.388 ± 0.019 | −0.395 ± 0.019 | −0.293 (Forest) |

The foundation models beat arcpy GWR on six of seven. The exception is Tokyo: the count is mostly set by the expected deaths, which a Poisson model handles and a regressor on raw counts does not. There even a global Poisson model ties GWR.

Two of the wins say more about GWR than about the foundation models. On PM2.5, local fits at sparse stations blow up, and even a global linear model halves GWR's error. On the vote, arcpy GWR failed outright at first: 85% of counties voted Republican, so some neighborhoods hold one class (ERROR 110242). It ran only with at least 120–240 neighbors, and its predictions were then worse than a global logistic model. Forest-based was the strongest ArcGIS tool on these sets, but it still trailed the best foundation model on six of seven (all but PM2.5).

## What I take from this

- A tabular foundation model with coordinates as features already matches or beats arcpy GWR on prediction, with no training and no bandwidth search, on synthetic data and six of seven real datasets. The open TabICLv2 does it too.
- Counts are the gap: on Tokyo mortality a Poisson GWR, or even a global Poisson model, still wins. Asking the model for a rate (deaths ÷ expected deaths) and multiplying back removes about two thirds of the gap (TabICLv2: +0.55 → +0.17 deviance), but GWR still wins by about 5 standard errors.
- Pretrained location embeddings did not help. SatCLIP (satellite-image location encoder) and pdfm_lite (a small PDFM-style graph autoencoder of each dataset's own covariates) gave no gain and sometimes hurt; the plain average of the 8 nearest locations' covariates did slightly better (−1.5% to −8%). Coordinates already carry the location; a useful embedding has to bring outside information, as Google's full PDFM does with searches and mobility.
- Outside data is what helps. Twenty-four public county columns (business mix, urban share, rural-urban code, natural amenities, food access) cut the vote error by about 20% for every model that could use them: TabFM 0.230 → 0.181 log loss, arcpy Forest-based 0.342 → 0.273. On obesity the gain was 3–5%. GWR could not absorb that many columns: five principal components helped it on obesity and hurt it on the vote, and with all 24 columns arcpy GWR in ArcGIS Pro 3.8.1 crashed the Python process. ArcGIS Pro 3.7.3 fits the same data, so I reported it to Esri with a reproduction.
- Do not build a local model at each place. Take local coefficients as the slopes of one global model.
- GWR still gives the cleaner coefficient maps, and it runs in seconds. For explaining a process, it is still the tool to use.
- Emerging Hot Spot Analysis can be reproduced exactly outside ArcGIS, and that makes forecasting hot spot categories possible. Over six crime types the forecast beats persistence clearly, and a seasonal baseline by a modest +0.04; always test against both.
- Check the weight license before you build on a foundation model. TabICLv2 and TimesFM 2.5 give the same results with open weights.

The synthetic grid is not real data, Georgia has only 159 counties, and the hot spot result is not yet significant. I will post the follow-up with the open models.
