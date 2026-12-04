# Phase 5 step 1: open-weight models against TabFM and arcpy

Same spatial block folds and seeds for every method. Lower is better in Phase 1 and NorthSea; higher is better in Phase 2. Mean ± standard error over seeds (n = seeds available).

## synthetic continuous (rmse)

| Method | Score | vs arcpy GWR (paired) |
|---|---|---|
| arcpy GWR (Pro 3.8.1) | 0.946 ± 0.034 (n=5) |  |
| GWR, gwr-cuda refit at each new point | 0.824 ± 0.035 (n=5) | -0.121 ± 0.012 (n=5) |
| arcpy Forest-based | 1.824 ± 0.011 (n=5) | 0.878 ± 0.036 (n=5) |
| arcpy Gradient Boosted | 1.412 ± 0.021 (n=5) | 0.467 ± 0.039 (n=5) |
| Global linear | 1.647 ± 0.035 (n=5) | 0.701 ± 0.042 (n=5) |
| TabFM v1 (non-commercial) | 0.678 ± 0.011 (n=5) | -0.268 ± 0.032 (n=5) |
| TabICLv2 (BSD-3) | 0.682 ± 0.009 (n=5) | -0.263 ± 0.035 (n=5) |
| Mitra (Apache-2.0), zero-shot | 0.798 ± 0.024 (n=5) | -0.147 ± 0.033 (n=5) |
| Mitra, 50 fine-tuning steps per fit | 0.745 ± 0.019 (n=5) | -0.201 ± 0.032 (n=5) |

## synthetic binary (log_loss)

| Method | Score | vs arcpy GWR (paired) |
|---|---|---|
| arcpy GWR (Pro 3.8.1) | 0.356 ± 0.005 (n=5) |  |
| GWR, gwr-cuda refit at each new point | 0.345 ± 0.006 (n=5) | -0.011 ± 0.002 (n=5) |
| arcpy Forest-based | 0.529 ± 0.012 (n=5) | 0.174 ± 0.011 (n=5) |
| arcpy Gradient Boosted | 0.524 ± 0.018 (n=5) | 0.168 ± 0.013 (n=5) |
| Global linear | 0.363 ± 0.006 (n=5) | 0.007 ± 0.002 (n=5) |
| TabFM v1 (non-commercial) | 0.363 ± 0.007 (n=5) | 0.007 ± 0.003 (n=5) |
| TabICLv2 (BSD-3) | 0.358 ± 0.008 (n=5) | 0.002 ± 0.003 (n=5) |
| Mitra (Apache-2.0), zero-shot | 0.364 ± 0.008 (n=5) | 0.008 ± 0.003 (n=5) |
| Mitra, 50 fine-tuning steps per fit | 0.362 ± 0.009 (n=5) | 0.006 ± 0.005 (n=5) |

## georgia continuous (rmse)

| Method | Score | vs arcpy GWR (paired) |
|---|---|---|
| arcpy GWR (Pro 3.8.1) | 3.652 ± 0.031 (n=5) |  |
| GWR, gwr-cuda refit at each new point | 3.574 ± 0.037 (n=5) | -0.077 ± 0.023 (n=5) |
| arcpy Forest-based | 3.972 ± 0.026 (n=5) | 0.320 ± 0.054 (n=5) |
| arcpy Gradient Boosted | 4.122 ± 0.106 (n=5) | 0.470 ± 0.133 (n=5) |
| Global linear | 4.081 ± 0.057 (n=5) | 0.430 ± 0.037 (n=5) |
| TabFM v1 (non-commercial) | 3.605 ± 0.035 (n=5) | -0.046 ± 0.047 (n=5) |
| TabICLv2 (BSD-3) | 3.532 ± 0.015 (n=5) | -0.120 ± 0.030 (n=5) |
| Mitra (Apache-2.0), zero-shot | 3.450 ± 0.030 (n=5) | -0.202 ± 0.039 (n=5) |
| Mitra, 50 fine-tuning steps per fit | 3.442 ± 0.058 (n=5) | -0.210 ± 0.059 (n=5) |

## georgia binary (log_loss)

| Method | Score | vs arcpy GWR (paired) |
|---|---|---|
| arcpy GWR (Pro 3.8.1) | 0.533 ± 0.006 (n=5) |  |
| GWR, gwr-cuda refit at each new point | 0.511 ± 0.008 (n=5) | -0.022 ± 0.004 (n=5) |
| arcpy Forest-based | 0.583 ± 0.011 (n=5) | 0.050 ± 0.016 (n=5) |
| arcpy Gradient Boosted | 0.635 ± 0.022 (n=5) | 0.102 ± 0.020 (n=5) |
| Global linear | 0.579 ± 0.005 (n=5) | 0.046 ± 0.002 (n=5) |
| TabFM v1 (non-commercial) | 0.502 ± 0.002 (n=5) | -0.031 ± 0.004 (n=5) |
| TabICLv2 (BSD-3) | 0.517 ± 0.003 (n=5) | -0.016 ± 0.003 (n=5) |
| Mitra (Apache-2.0), zero-shot | 0.505 ± 0.004 (n=5) | -0.027 ± 0.002 (n=5) |
| Mitra, 50 fine-tuning steps per fit | 0.511 ± 0.003 (n=5) | -0.021 ± 0.005 (n=5) |

# Phase 5 step 2: real datasets, native task

Sources and feature choices: `docs/datasets.md`. Sets over 10,000 rows are a fixed 10k sample.

## tokyo count (poisson_deviance)

| Method | Score | vs arcpy GWR (paired) |
|---|---|---|
| arcpy GWR (Pro 3.8.1) | 1.643 ± 0.015 (n=5) |  |
| GWR, gwr-cuda refit at each new point | 1.708 ± 0.022 (n=5) | 0.066 ± 0.016 (n=5) |
| arcpy Forest-based | 20.336 ± 1.126 (n=5) | 18.694 ± 1.125 (n=5) |
| arcpy Gradient Boosted | 16.360 ± 1.145 (n=5) | 14.718 ± 1.143 (n=5) |
| Global linear / GLM | 1.602 ± 0.018 (n=5) | -0.040 ± 0.023 (n=5) |
| TabFM v1 (non-commercial) | 2.335 ± 0.286 (n=5) | 0.692 ± 0.278 (n=5) |
| TabICLv2 (BSD-3) | 2.194 ± 0.183 (n=5) | 0.552 ± 0.182 (n=5) |
| Mitra (Apache-2.0), zero-shot | 2.639 ± 0.108 (n=5) | 0.997 ± 0.097 (n=5) |
| TabICLv2 + pdfm_lite embedding (16) | 2.327 ± 0.233 (n=5) | 0.685 ± 0.229 (n=5) |
| TabICLv2 + neighbor-mean covariates (control) | 2.011 ± 0.134 (n=5) | 0.368 ± 0.135 (n=5) |
| TabFM v1, rate target (y / expected) | 1.789 ± 0.028 (n=5) | 0.146 ± 0.024 (n=5) |
| TabICLv2, rate target (y / expected) | 1.817 ± 0.035 (n=5) | 0.174 ± 0.031 (n=5) |
| Mitra, rate target (y / expected) | 1.877 ± 0.034 (n=5) | 0.234 ± 0.033 (n=5) |

## clearwater binary (log_loss)

| Method | Score | vs arcpy GWR (paired) |
|---|---|---|
| arcpy GWR (Pro 3.8.1) | 0.619 ± 0.010 (n=5) |  |
| GWR, gwr-cuda refit at each new point | 0.611 ± 0.010 (n=5) | -0.008 ± 0.001 (n=5) |
| arcpy Forest-based | 0.756 ± 0.008 (n=5) | 0.137 ± 0.016 (n=5) |
| arcpy Gradient Boosted | 0.884 ± 0.028 (n=5) | 0.265 ± 0.024 (n=5) |
| Global linear / GLM | 0.606 ± 0.006 (n=5) | -0.013 ± 0.006 (n=5) |
| TabFM v1 (non-commercial) | 0.591 ± 0.008 (n=5) | -0.028 ± 0.015 (n=5) |
| TabICLv2 (BSD-3) | 0.570 ± 0.005 (n=5) | -0.050 ± 0.009 (n=5) |
| Mitra (Apache-2.0), zero-shot | 0.567 ± 0.005 (n=5) | -0.052 ± 0.009 (n=5) |
| TabICLv2 + pdfm_lite embedding (16) | 0.555 ± 0.009 (n=5) | -0.064 ± 0.010 (n=5) |
| TabICLv2 + neighbor-mean covariates (control) | 0.583 ± 0.011 (n=5) | -0.036 ± 0.013 (n=5) |

## seattle continuous (rmse)

| Method | Score | vs arcpy GWR (paired) |
|---|---|---|
| arcpy GWR (Pro 3.8.1) | 0.098 ± 0.001 (n=5) |  |
| GWR, gwr-cuda refit at each new point | 0.099 ± 0.001 (n=5) | 0.001 ± 0.001 (n=5) |
| arcpy Forest-based | 0.099 ± 0.001 (n=5) | 0.000 ± 0.001 (n=5) |
| arcpy Gradient Boosted | 0.103 ± 0.001 (n=5) | 0.004 ± 0.002 (n=5) |
| Global linear / GLM | 0.148 ± 0.001 (n=5) | 0.050 ± 0.002 (n=5) |
| TabFM v1 (non-commercial) | 0.095 ± 0.001 (n=5) | -0.003 ± 0.001 (n=5) |
| TabICLv2 (BSD-3) | 0.089 ± 0.001 (n=5) | -0.010 ± 0.001 (n=5) |
| Mitra (Apache-2.0), zero-shot | 0.089 ± 0.001 (n=5) | -0.009 ± 0.001 (n=5) |
| TabICLv2 + pdfm_lite embedding (16) | 0.092 ± 0.001 (n=5) | -0.006 ± 0.001 (n=5) |
| TabICLv2 + neighbor-mean covariates (control) | 0.087 ± 0.001 (n=5) | -0.012 ± 0.001 (n=5) |

## pm25 continuous (rmse)

| Method | Score | vs arcpy GWR (paired) |
|---|---|---|
| arcpy GWR (Pro 3.8.1) | 18.524 ± 1.765 (n=5) |  |
| GWR, gwr-cuda refit at each new point | 18.634 ± 2.625 (n=5) | 0.110 ± 1.531 (n=5) |
| arcpy Forest-based | 8.920 ± 0.137 (n=5) | -9.603 ± 1.711 (n=5) |
| arcpy Gradient Boosted | 9.311 ± 0.075 (n=5) | -9.213 ± 1.796 (n=5) |
| Global linear / GLM | 10.093 ± 0.224 (n=5) | -8.430 ± 1.844 (n=5) |
| TabFM v1 (non-commercial) | 8.950 ± 0.256 (n=5) | -9.573 ± 1.634 (n=5) |
| TabICLv2 (BSD-3) | 9.078 ± 0.183 (n=5) | -9.445 ± 1.690 (n=5) |
| Mitra (Apache-2.0), zero-shot | 8.998 ± 0.198 (n=5) | -9.526 ± 1.589 (n=5) |
| TabICLv2 + SatCLIP embedding (16 PCA) | 9.084 ± 0.120 (n=5) | -9.440 ± 1.712 (n=5) |
| TabICLv2 + pdfm_lite embedding (16) | 9.109 ± 0.099 (n=5) | -9.414 ± 1.733 (n=5) |
| TabICLv2 + neighbor-mean covariates (control) | 9.121 ± 0.094 (n=5) | -9.403 ± 1.681 (n=5) |

## sdoh continuous (rmse)

| Method | Score | vs arcpy GWR (paired) |
|---|---|---|
| arcpy GWR (Pro 3.8.1) | 7.391 ± 0.021 (n=5) |  |
| GWR, gwr-cuda refit at each new point | 7.718 ± 0.039 (n=5) | 0.327 ± 0.021 (n=5) |
| arcpy Forest-based | 5.977 ± 0.010 (n=5) | -1.414 ± 0.023 (n=5) |
| arcpy Gradient Boosted | 6.374 ± 0.028 (n=5) | -1.016 ± 0.044 (n=5) |
| Global linear / GLM | 7.443 ± 0.019 (n=5) | 0.052 ± 0.023 (n=5) |
| TabFM v1 (non-commercial) | 5.901 ± 0.018 (n=5) | -1.490 ± 0.009 (n=5) |
| TabICLv2 (BSD-3) | 5.622 ± 0.021 (n=5) | -1.769 ± 0.033 (n=5) |
| Mitra (Apache-2.0), zero-shot | 5.777 ± 0.011 (n=5) | -1.614 ± 0.023 (n=5) |
| TabICLv2 + SatCLIP embedding (16 PCA) | 5.647 ± 0.012 (n=5) | -1.744 ± 0.013 (n=5) |
| TabICLv2 + pdfm_lite embedding (16) | 5.632 ± 0.026 (n=5) | -1.759 ± 0.032 (n=5) |
| TabICLv2 + neighbor-mean covariates (control) | 5.538 ± 0.021 (n=5) | -1.853 ± 0.030 (n=5) |

## places continuous (rmse)

| Method | Score | vs arcpy GWR (paired) |
|---|---|---|
| arcpy GWR (Pro 3.8.1) | 2.859 ± 0.008 (n=5) |  |
| GWR, gwr-cuda refit at each new point | 2.856 ± 0.023 (n=5) | -0.002 ± 0.020 (n=5) |
| arcpy Forest-based | 2.803 ± 0.010 (n=5) | -0.056 ± 0.012 (n=5) |
| arcpy Gradient Boosted | 2.979 ± 0.033 (n=5) | 0.120 ± 0.035 (n=5) |
| Global linear / GLM | 3.053 ± 0.027 (n=5) | 0.195 ± 0.020 (n=5) |
| TabFM v1 (non-commercial) | 2.575 ± 0.019 (n=5) | -0.284 ± 0.017 (n=5) |
| TabICLv2 (BSD-3) | 2.643 ± 0.026 (n=5) | -0.216 ± 0.020 (n=5) |
| Mitra (Apache-2.0), zero-shot | 2.743 ± 0.026 (n=5) | -0.116 ± 0.022 (n=5) |
| TabICLv2 + SatCLIP embedding (16 PCA) | 2.614 ± 0.011 (n=5) | -0.244 ± 0.011 (n=5) |
| TabICLv2 + pdfm_lite embedding (16) | 2.700 ± 0.013 (n=5) | -0.158 ± 0.013 (n=5) |
| TabICLv2 + neighbor-mean covariates (control) | 2.653 ± 0.004 (n=5) | -0.206 ± 0.004 (n=5) |
| arcpy GWR + outside signals (5 PCs) | 2.759 ± 0.012 (n=5) | -0.100 ± 0.008 (n=5) |
| arcpy GWR + outside signals (24 columns) | 3.207 ± 0.245 (n=5) | 0.349 ± 0.246 (n=5) |
| GWR, gwr-cuda refit + outside signals (5 PCs) | 2.734 ± 0.017 (n=5) | -0.124 ± 0.010 (n=5) |
| GWR, gwr-cuda refit + outside signals (24 columns) | 2.978 ± 0.093 (n=5) | 0.119 ± 0.093 (n=5) |
| arcpy Forest-based + outside signals | 2.682 ± 0.010 (n=5) | -0.177 ± 0.007 (n=5) |
| Global linear / GLM + outside signals | 3.111 ± 0.093 (n=5) | 0.253 ± 0.092 (n=5) |
| TabFM v1 + outside signals | 2.498 ± 0.014 (n=5) | -0.361 ± 0.012 (n=5) |
| TabICLv2 + outside signals | 2.525 ± 0.017 (n=5) | -0.334 ± 0.014 (n=5) |

## election binary (log_loss)

| Method | Score | vs arcpy GWR (paired) |
|---|---|---|
| arcpy GWR (Pro 3.8.1) | 0.635 ± 0.021 (n=5) |  |
| GWR, gwr-cuda refit at each new point | 0.380 ± 0.016 (n=5) | -0.255 ± 0.016 (n=5) |
| arcpy Forest-based | 0.342 ± 0.002 (n=5) | -0.293 ± 0.022 (n=5) |
| arcpy Gradient Boosted | 0.344 ± 0.007 (n=5) | -0.292 ± 0.017 (n=5) |
| Global linear / GLM | 0.391 ± 0.004 (n=5) | -0.244 ± 0.018 (n=5) |
| TabFM v1 (non-commercial) | 0.230 ± 0.002 (n=5) | -0.406 ± 0.021 (n=5) |
| TabICLv2 (BSD-3) | 0.247 ± 0.003 (n=5) | -0.388 ± 0.019 (n=5) |
| Mitra (Apache-2.0), zero-shot | 0.240 ± 0.002 (n=5) | -0.395 ± 0.019 (n=5) |
| TabICLv2 + SatCLIP embedding (16 PCA) | 0.254 ± 0.005 (n=5) | -0.381 ± 0.018 (n=5) |
| TabICLv2 + pdfm_lite embedding (16) | 0.252 ± 0.001 (n=5) | -0.384 ± 0.020 (n=5) |
| TabICLv2 + neighbor-mean covariates (control) | 0.243 ± 0.004 (n=5) | -0.392 ± 0.020 (n=5) |
| arcpy GWR + outside signals (5 PCs) | 0.723 ± 0.012 (n=5) | 0.088 ± 0.019 (n=5) |
| arcpy GWR + outside signals (24 columns) | 0.691 ± 0.051 (n=5) | 0.056 ± 0.048 (n=5) |
| GWR, gwr-cuda refit + outside signals (5 PCs) | 0.418 ± 0.027 (n=5) | -0.218 ± 0.022 (n=5) |
| GWR, gwr-cuda refit + outside signals (24 columns) | 0.343 ± 0.011 (n=5) | -0.292 ± 0.011 (n=5) |
| arcpy Forest-based + outside signals | 0.273 ± 0.003 (n=5) | -0.363 ± 0.019 (n=5) |
| Global linear / GLM + outside signals | 0.315 ± 0.005 (n=5) | -0.321 ± 0.023 (n=5) |
| TabFM v1 + outside signals | 0.181 ± 0.001 (n=5) | -0.454 ± 0.020 (n=5) |
| TabICLv2 + outside signals | 0.195 ± 0.002 (n=5) | -0.441 ± 0.021 (n=5) |

## Chicago hot spot category forecast, 8 origins (accuracy)

| Method | Accuracy | vs persistence (paired) |
|---|---|---|
| persistence | 0.668 ± 0.042 (n=8) |  |
| seasonal_naive | 0.642 ± 0.054 (n=8) | -0.026 ± 0.067 (n=8) |
| TimesFM 3.0 (non-commercial): forecast | 0.723 ± 0.037 (n=8) | 0.055 ± 0.051 (n=8) |
| TimesFM 3.0 (non-commercial): forecast_lag_cov | 0.730 ± 0.033 (n=8) | 0.062 ± 0.048 (n=8) |
| TimesFM 3.0 (non-commercial): forecast_blend | 0.723 ± 0.039 (n=8) | 0.055 ± 0.052 (n=8) |
| TabFM direct classifier (no forecaster) | 0.602 ± 0.052 (n=8) | -0.066 ± 0.030 (n=8) |
| TimesFM 2.5 (Apache-2.0): forecast | 0.721 ± 0.032 (n=8) | 0.054 ± 0.047 (n=8) |
| TimesFM 2.5 (Apache-2.0): forecast_blend | 0.724 ± 0.034 (n=8) | 0.057 ± 0.049 (n=8) |
| Chronos-2 (Apache-2.0): forecast | 0.698 ± 0.034 (n=8) | 0.030 ± 0.044 (n=8) |
| Chronos-2 (Apache-2.0): forecast_lag_cov | 0.698 ± 0.028 (n=8) | 0.031 ± 0.037 (n=8) |
| Chronos-2 (Apache-2.0): forecast_blend | 0.704 ± 0.036 (n=8) | 0.036 ± 0.047 (n=8) |

## Chicago, 12 origins x 6 crime types: forecast accuracy minus naive baselines (paired by origin)

Each forecaster cell: minus persistence / minus seasonal naive (same month last year). Plain forecast route (no covariates), h = 6, window 36. Pooled SE treats the 72 type-origin pairs as independent, which overstates certainty.

| Crime type | Persistence accuracy | Seasonal naive accuracy | TimesFM 2.5 | Chronos-2 | TimesFM 3.0 |
|---|---|---|---|---|---|
| burglary | 0.629 ± 0.038 | 0.633 ± 0.037 | 0.058 ± 0.031 / 0.054 ± 0.026 | 0.037 ± 0.030 / 0.033 ± 0.028 | 0.055 ± 0.034 / 0.051 ± 0.027 |
| robbery | 0.635 ± 0.026 | 0.667 ± 0.015 | 0.070 ± 0.026 / 0.039 ± 0.030 | 0.053 ± 0.025 / 0.021 ± 0.028 | 0.062 ± 0.029 / 0.031 ± 0.031 |
| motor vehicle theft | 0.555 ± 0.045 | 0.525 ± 0.057 | 0.091 ± 0.033 / 0.120 ± 0.041 | 0.073 ± 0.022 / 0.103 ± 0.038 | 0.091 ± 0.031 / 0.121 ± 0.041 |
| assault | 0.484 ± 0.022 | 0.693 ± 0.018 | 0.187 ± 0.034 / -0.021 ± 0.025 | 0.204 ± 0.038 / -0.004 ± 0.025 | 0.185 ± 0.034 / -0.023 ± 0.025 |
| battery | 0.490 ± 0.028 | 0.728 ± 0.037 | 0.220 ± 0.037 / -0.018 ± 0.027 | 0.229 ± 0.043 / -0.010 ± 0.019 | 0.216 ± 0.039 / -0.022 ± 0.027 |
| theft | 0.712 ± 0.026 | 0.745 ± 0.040 | 0.095 ± 0.021 / 0.061 ± 0.024 | 0.069 ± 0.022 / 0.036 ± 0.022 | 0.093 ± 0.020 / 0.060 ± 0.022 |
| all types (pooled origins) |  |  | 0.120 ± 0.014 (n=72) / 0.039 ± 0.013 (n=72) | 0.111 ± 0.015 (n=72) / 0.030 ± 0.012 (n=72) | 0.117 ± 0.014 (n=72) / 0.036 ± 0.013 (n=72) |

## NorthSea water depth (RMSE, m)

| Method | Wells from 2010 | Block folds |
|---|---|---|
| nearest | 58.2 | 140.2 |
| idw | 73.6 | 170.4 |
| kriging_exponential | 51.0 | 150.7 |
| kriging_matern32 | 55.9 | failed |
| TabFM v1: xy | 47.4 | 142.9 |
| TabFM v1: xy_country | 48.4 | 138.2 |
| TabICLv2: xy | 47.7 | 131.4 |
| TabICLv2: xy_country | 48.7 | 140.6 |
| Mitra: xy | 105.8 | 171.8 |
| Mitra: xy_country | 104.3 | 170.3 |
| Mitra 50-step fine-tune: xy | 74.0 | 167.9 |
| Mitra 50-step fine-tune: xy_country | 75.5 | 163.2 |
