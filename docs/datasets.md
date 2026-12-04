# Real datasets (Phase 5 step 2)

Loaded by `geofm.data.real(name)`; raw files go in `data/cache/real/` (git-ignored). Coordinates are planar km.
Sets over 10,000 rows use a fixed random sample of 10,000 (seed 0), so GWR stays tractable on CPU.

| Name | Rows used | Task | Target ~ features | Source (license) | Download |
|---|---|---|---|---|---|
| tokyo | 262 | count | deaths 25-64 ~ OCC_TEC, OWNH, POP65, UNEMP, log(expected deaths) | pysal/mgwr test data (BSD-3) | `raw.githubusercontent.com/pysal/mgwr/master/mgwr/tests/tokyo/Tokyomortality.csv` |
| clearwater | 239 | binary | landslide ~ Elev, Slope, SinAspct, CosAspct, AbsSouth, DistStrm | pysal/mgwr test data (BSD-3) | `.../mgwr/tests/clearwater/landslides.csv` |
| seattle | 10,000 of 16,581 | continuous | log10 price ~ bathrooms, sqft_living, sqft_lot, grade, condition, age | GeoAggregator (MIT; King County sales) | `raw.githubusercontent.com/ruid7181/GeoAggregator/master/data/tabular_datasets/seattle_house_price_ds.csv` |
| pm25 | 1,456 | continuous | PM2.5 ~ dem, aod, t2m, tp, dwi, r, wind (scaled) | GeoAggregator (MIT) | `.../pm25_data_scaled.csv` |
| sdoh | 10,000 of 71,9xx CONUS tracts | continuous | poverty rate ~ 14 SVI variables | GeoAggregator (MIT; CDC SVI 2014) | `.../us_sdoh_2014.csv` |
| places | 2,921 CONUS counties | continuous | adult obesity ~ physical inactivity, smoking, uninsured, short sleep, binge drinking | CDC PLACES county 2025 (public domain) | `data.cdc.gov/api/v3/views/i46a-9kgh/query.csv` |
| election | 2,921 CONUS counties | binary | Republican won 2024 ~ log population, uninsured, smoking, inactivity, binge, depression, checkup (PLACES) | tonmcg/US_County_Level_Election_Results_08-24 (MIT) + PLACES | `.../2024_US_County_Level_Presidential_Results.csv` |

Choices and deviations:
- Features follow each source's reference model (mgwr examples, GeoAggregator `TabDataColumns`) so published numbers stay comparable.
- Tokyo: the mgwr example uses log(expected) as an offset. arcpy GWR Count has no offset, so every method gets it as a covariate.
- Seattle: GeoAggregator's `waterfront` and `view` dropped for every method. They are rare dummies, constant in most GWR neighborhoods, so local fits are singular (arcpy ERROR 110222, gwr-cuda LinAlgError).
- PLACES: only core BRFSS measures. The social-need measures (food insecurity, food stamps, loneliness) are missing for 11 whole states; KY and PA lack every measure, so they drop out.
- Election: MEDSL county returns (CC0) need a Dataverse guestbook with name and email, so the MIT tonmcg copy is used. The Census ACS API now redirects requests without a key, so PLACES measures stand in for ACS covariates.
- King County house sales (21,613) are not a separate set: `seattle` is derived from them.
- GWR failures and the rules applied (recorded per fold):
  - arcpy ERROR 110222 (local multicollinearity) or 110242 (a neighborhood with one class, e.g. the election data where 85% of counties are Republican): double the golden-search lower bound (30, 60, ... 480) and retry (`min_neighbors` in meta.json). gwr-cuda does the same on a singular local fit (`gwr_min_neighbors`).
  - arcpy GWR crash (ArcGIS Pro 3.8.1, BINARY with the 24 outside columns on the vote): the golden search stops Python with "_PyThreadState_Attach: non-NULL old thread state", so the retry rule cannot run. Those runs come from ArcGIS Pro 3.7.3 (win-workstation), which fits them; `meta.json` records the version. Report: `reports/esri-gwr-crash/`.
  - Outside columns in arcpy cases are z-scored: arcpy Forest rejects small-valued fields (ERROR 110180). Predictions of GWR and Forest do not depend on the scale of an explanatory variable.
  - arcpy ERROR 110256 (prediction points outside the 30% extended extent of the training features; a block fold at the edge of the map): GWR predicts the points inside the extent; the rest use arcpy's fitted local model at the nearest training feature (`n_nearest_local_model`).

## Location embeddings (Phase 5 step 3)

Built once, cached in `data/cache/real/` (gitignored), row-aligned with `data.real(name)`; a mismatch raises.

| Embedding | Source and license | Build | Datasets |
|---|---|---|---|
| SatCLIP ViT16-L40 | Microsoft, MIT; weights `microsoft/SatCLIP-ViT16-L40` on Hugging Face | `uv run --python 3.11 --with git+https://github.com/microsoft/satclip.git --with pandas --with pyarrow --with requests python scripts/embed_satclip.py` | pm25, sdoh, places, election (lon/lat) |
| pdfm_lite | `../pdfm_lite` (`train`, `extract_embeddings`, unchanged); graph: 8 nearest locations + 10 nearest covariate profiles | `../pdfm_lite/.venv/bin/python scripts/embed_pdfm_lite.py` | all seven |
| lagx (control) | mean covariates of the 8 nearest locations | computed on load | all seven |

All three use coordinates and covariates only, never the target. They are built over all rows (unsupervised, transductive, as kriging the covariates would be). Google's PDFM embeddings are not used: they need a research access request (BigQuery listing).

## Outside signals per county (places, election)

Public files only (the Esri Living Atlas subscriber layers need a working ArcGIS token).
Built by `uv run --with pandas --with openpyxl --with xlrd python scripts/build_outside_county.py` into
`data/cache/outside/county_outside.csv` (gitignored); `data.location_embedding(name, "outside")` joins it by county FIPS.
13 of 2,921 counties have a gap in some column (mostly Connecticut, whose 2022 Census codes changed); gaps get the state median, then the national median.

| Columns | Source | Vintage |
|---|---|---|
| Establishment shares: fast food (NAICS 722513), full-service restaurants (722511), bars (722410), fitness (713940), grocery (445110), convenience (445131), religious organizations (813110), manufacturing (31), mining (21); establishments per 1,000 people | Census County Business Patterns, `cbp22co.zip` (www2.census.gov) | 2022 |
| Percent urban population, log population density | Census `2020_UA_COUNTY.xlsx` | 2020 |
| Rural-Urban Continuum Code | USDA ERS, `Ruralurbancontinuumcodes2023.csv` | 2023 |
| Natural amenities: January temperature and sun, July temperature and humidity, topography, water area (z-scores), amenity scale | USDA ERS Natural Amenities Scale, `natamenf_1_.xls` | 1999 (climate 1941-70) |
| Low supermarket access at 1 mile and 10 miles, households without a vehicle and low access, SNAP household share (population-weighted from tracts) | USDA ERS Food Access Research Atlas (now Large Retailer Access Map) 2019 | 2019 |

Leakage rule: no column comes from CDC PLACES / BRFSS (the obesity source) or from election returns.
`outpc5` reduces the 24 columns (standardized) to 5 principal components so arcpy GWR can fit them.
EPA National Walkability Index was planned, but its map service timed out on the per-state county statistics; not used.

## Four external tests for the GWR comparison

These four public datasets are outside the current eight-case benchmark. Lock the model, predictor list and scoring rule before the first evaluation. Keep records with identical coordinates in the same fold. Use the same rows and projected coordinates for the foundation model and ArcPy. Report every fold. Keep binary log loss and regression MAE in separate columns.

| Dataset | Target and predictors | Geographic test and access |
| --- | --- | --- |
| **Ecuador landslides** | Binary landslide indicator at 751 sampled locations. Start with slope, horizontal curvature, vertical curvature and log contributing area. The label describes the sampled inventory. | Hold out terrain blocks in the tropical Andes. This tests whether the Clearwater result transfers to another landscape. The package supplies eastings and northings in WGS84 UTM 17S. Load `mlr3spatiotempcv::ecuador` or `tsk("ecuador")`. [Task definition and original study attribution](https://rdrr.io/cran/mlr3spatiotempcv/src/R/Task_classif_ecuador.R) · [Fields and row count](https://www.stat.ethz.ch/CRAN/web/packages/mlr3spatiotempcv/vignettes/mlr3spatiotempcv.html) |
| **Chicago food inspections** | Binary failure at a routine inspection. Select 2022–2024 canvass inspections with coordinates. Code Fail as 1 and both pass outcomes as 0. Keep the first eligible inspection per license and site. Use facility type, recorded risk category and calendar month. Exclude violations and inspector findings. | Project latitude and longitude to UTM 16N. Hold out neighborhood blocks. This tests a city process with a different cause of spatial dependence than landslides. Use the post-July-2018 procedure, deduplicate inspections, and record the retained class counts. [City data and download](https://data.cityofchicago.org/Health-Human-Services/Food-Inspections/4ijn-s7e5) · [Post-change view](https://data.cityofchicago.org/Health-Human-Services/Food-Inspections-7-1-2018-Present/qizy-d2wf) |
| **Meuse floodplain soil** | Continuous topsoil zinc concentration in mg/kg at 155 sites. Use elevation and distance to the river. Exclude other measured metals to represent prediction at an unsampled location. Score MAE in mg/kg. | Hold out contiguous river reaches. This is a small-sample test of a smooth spatial gradient. Use the supplied Dutch RD meter coordinates. In R, use `data(meuse, package="sp")`. [Fields, units and coordinate system](https://cran.ma.imperial.ac.uk/web/packages/sp/refman/sp.html) |
| **California housing** | Continuous median house value at 20,640 census block groups. Use median income, housing age, rooms, bedrooms, population and occupancy. Convert predictions to dollars for MAE. | Load `fetch_california_housing(as_frame=True)`. Project longitude and latitude to California Albers. Freeze a 10,000-row sample to match the existing ArcPy budget. Hold out geographic blocks and keep coincident locations together. This tests regional transfer beyond Seattle. [Source and download checksum](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/datasets/_california_housing.py) · [1990 census provenance](https://scikit-learn.org/1.3/datasets/real_world.html#california-housing-dataset) |

Start with Ecuador and Meuse. They give one classification and one regression test with a short ArcPy run. Record the download date, input hash, spatial reference, missing-data exclusions, fold assignments, and source attribution before scoring. The locked external evaluation uses the source snapshots and split definitions recorded in the [external benchmark report](../results/external-tabdpt/README.md). Potential overlap with TabDPT pretraining remains unverified.
