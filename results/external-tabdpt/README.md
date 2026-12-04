# External test of TabDPT against ArcPy GWR

## What happened on new data

| Case | Metric | ArcPy GWR | TabDPT alone | Local logistic alone | Fixed candidate | Folds won / 5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Ecuador | Log loss | 0.72336 | 1.03429 | 0.64655 | 0.64048 | 4 |
| Meuse | MAE (mg/kg) | 242.46 | 160.85 | — | 160.85 | 5 |
| Chicago | Log loss | 0.60750 | 0.59638 | 0.60094 | 0.59971 | 5 |
| California | MAE ($) | 69,677.24 | 53,188.89 | — | 53,188.89 | 4 |

The fixed candidate had lower pooled error than ArcPy GWR on 4 of four external datasets and 18 of 20 individual folds. Plain TabDPT won 3 of four pooled comparisons. A lower score is better. The results are exploratory across geography because each case has one spatial partition. [Full fold scores](scored/scores.csv) · [Verified pooled scores](summary.csv) · [ArcPy outputs and fit logs](arcpy/)

Meuse had the largest relative reduction among the two initial cases. The candidate reduced zinc MAE by 33.7%. GWR used the nearest fitted local model for 25 of 155 held-out observations outside its prediction extent. On Ecuador, the fixed candidate reduced log loss by 11.5%. Its spatial-only component also beat GWR. The binary foundation model on its own lost all five Ecuador folds.

On Chicago, ArcPy widened its minimum neighborhood to 120 for all five folds after collinearity errors. Two held-out sites used the nearest fitted local model. The fixed blend won every fold against GWR, although plain TabDPT had lower pooled log loss than the blend.

## Residual spatial statistics

ArcGIS Pro 3.8.1 computed Global Moran’s I from the pooled held-out residuals with the same row-standardized eight-neighbor matrix for both predictors in each case. Positive values indicate that nearby errors tend to share a sign. [ArcPy statistic, z-score and p-value](moran/)

| Case | GWR Moran’s I | Candidate Moran’s I |
| --- | ---: | ---: |
| California | 0.08551 | 0.55319 |
| Chicago | 0.04927 | 0.04431 |
| Ecuador | 0.23015 | 0.21178 |
| Meuse | 0.44566 | 0.27293 |

## Fixed prediction rule

This is the first evaluation of the published rule on these four project-external datasets. Each test row receives one prediction while its geographic fold is withheld. For regression the candidate is the frozen TabDPT prediction. For classification the candidate is 10% TabDPT probability and 90% distance-weighted logistic probability. The classifier's radius and ridge penalty come from the original experiment. Every binary comparison includes the foundation-only and local-only controls. The run uses one five-fold split per dataset. Potential overlap with TabDPT pretraining is unknown. [Original rule and checkpoint](../tabicl-spatial-logit/README.md)

## Cases and geographic splits

| Case | Input and target | Rows and split |
| --- | --- | --- |
| Ecuador landslides | Slope, horizontal and vertical curvature, and log contributing area predict the sampled landslide indicator. | All 751 sites, including 500 positives. WGS84 UTM 17S coordinates determine the terrain blocks. |
| Meuse zinc | Elevation and field-measured distance to the river predict topsoil zinc in mg/kg. | All 155 sites. Each of five contiguous northing bands holds out 31 sites. Northing is a proxy for position along the floodplain. |
| Chicago inspections | Restaurant indicator, numeric risk class and calendar month predict a failed canvass inspection. Both pass outcomes count as zero. | 9,226 sites and 2,664 failures from 26,632 source inspections in 2022–2024. Retain eligible rows with positive license IDs, complete inputs and known outcomes. Sort by date and inspection ID. Keep the first per license and then the first per coordinate pair. |
| California housing | Income, house age, rooms and bedrooms per household, population, and occupancy predict median house value in source dollars. | Sort a fixed random sample of 10,000 of 20,640 block groups back into source order. Split California Albers coordinates into blocks. |

Ecuador, Chicago and California use the repository's seed-zero 5-by-5 spatial grid. It assigns grid cells to five folds. Locations with identical coordinates stay together. Urban density makes fold sizes unequal. Pooled scores give each row equal weight. The case builder centers the projected coordinates and stores them in kilometers. The GWR runner translates them to its planar meter grid, preserving pairwise distances. [Input hashes, field order, CRS and fold sizes](manifest.json) · [Case files](cases/) · [Public sources and dataset descriptions](../../docs/datasets.md#four-external-tests-for-the-gwr-comparison)

## Reproduction

The source snapshot was downloaded on 2026-12-04. The Ecuador and Meuse files come from the CRAN source mirrors. California uses the scikit-learn source archive. Chicago uses the city's Socrata resource `4ijn-s7e5.csv`. Request `inspection_id,license_,facility_type,risk,inspection_date,results,latitude,longitude`. Select `Canvass` inspections from 2022-01-01 inclusive through 2025-01-01 exclusive. Order by inspection date and ID. The recorded query limit was 100,000. [Ecuador data](https://raw.githubusercontent.com/cran/mlr3spatiotempcv/master/data/ecuador.rda) · [Meuse data](https://raw.githubusercontent.com/cran/sp/master/data/meuse.rda) · [California archive](https://ndownloader.figshare.com/files/5976036) · [Chicago data](https://data.cityofchicago.org/Health-Human-Services/Food-Inspections/4ijn-s7e5)

1. Place the four source files named in the manifest in `data/cache/external/`.
2. Run `PYTHONPATH=. python scripts/build_external_tabdpt.py` with pyreadr, pyproj, pandas and NumPy available.
3. Run the [ArcPy runner](run_arcpy.py) with ArcGIS Pro Python. It fits adaptive bisquare GWR with golden-search bandwidth selection independently inside each fold. Local geodatabases use Windows temporary storage.
4. Run `python -m geofm.bench_tabdpt TASK results/external-tabdpt/model CASE.csv` for each case. GPU host used four GPUs in a detached tmux session, the cached TabDPT 1.3 weights and the same single-estimator settings as the original benchmark.
5. Run `python -m geofm.bench_spatial_logit --local --spatial-weight 0.9 --base results/external-tabdpt/model --out results/external-tabdpt/scored results/external-tabdpt/cases/*.csv` from the repository root.

## California residual map

<img src="california-residuals.png" width="700" alt="Two maps show held-out errors for ArcPy GWR and TabDPT at the same California block groups with the same dollar color scale.">

Red points indicate underestimates. Blue points indicate overestimates. The color scale saturates at ±$150,000. The score calculation uses all errors at their full values. TabDPT reduced the average dollar error but left stronger geographic clustering, with Moran’s I of 0.55319 versus 0.08551 for GWR. Coincident points can overlap on the map.
