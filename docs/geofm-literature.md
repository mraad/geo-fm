# Geospatial foundation models for GWR, classification, hot spots and emerging hot spots: literature review

Review date: 2026-12-03. Companion to `docs/literature.md`, which covers fine-tunable tabular and time-series models and open GWR data. This review asks a wider question: is there a geospatial foundation model (GeoFM) that can do GWR-style regression, spatial classification, hot spot analysis (Gi*) and Emerging Hot Spot Analysis (EHSA)?

## 1. Bottom line

- **No model does this today.** "Geospatial foundation model" in the literature almost always means an Earth-observation (satellite image) model or a location encoder. None of them outputs local regression coefficients, Gi* z-scores or EHSA categories.
- **The closest working parts are the ones this project already uses:** tabular in-context models with coordinates (TabPFN, TabICL, TabFM) and time-series models (TimesFM, Chronos-2). The 2026 IJGIS TabPFN study and its GSA extension are the only peer-reviewed work that tests a tabular FM against GWR-type processes.
- **Two new directions are worth adding to the plan:**
  1. Location embeddings (PDFM, SatCLIP, AlphaEarth) as extra columns for the tabular model.
  2. Synthetic-only pretraining of spatio-temporal models (NeoST, 2026). This supports the plan's step 4, pretraining on synthetic GWR/SAR processes.
- **Hot spots and EHSA have no foundation-model literature.** Deep crime-forecasting models (ST-HSL, ST-HHOL) are trained per city and predict counts, not Gi* categories. Forecasting EHSA categories with a foundation model, as this project does, still appears to be new.

## 2. What "geospatial foundation model" means in 2026

| Family | What it is | Examples | Fits GWR / hot spots? |
|---|---|---|---|
| Earth-observation (imagery) FMs | Pretrained on satellite image chips; fine-tuned for segmentation, flood or crop maps | Prithvi-EO-2.0 (NASA/IBM), Clay, TerraMind, Copernicus-FM, DOFA | No. Raster in, raster out. They can supply covariates. |
| Location encoders and embedding fields | Map a coordinate (or area) to a vector learned from images, maps, mobility or search data | SatCLIP, GeoCLIP, AlphaEarth Foundations (64 bands, 10 m, land only), Google PDFM (US counties and ZIP codes), OSMGraphCLIP, SLED, LoCA | Partly. The vectors are features for a downstream regressor; no local coefficients. |
| Tabular FMs used on spatial data | In-context models fed x, y and covariates | TabPFN-GSA, TabPFN + kriging prior (KpR), TabICLv2, TabFM, Mitra | Yes for prediction and classification. Local slopes need a wrapper (this project's GlobalGW). |
| Spatio-temporal FMs | Pretrained across many urban or sensor series; zero-shot or few-shot forecasting on a graph or grid | UniST, OpenCity, FactoST-v2, NeoST, UrbanGPT | Forecasting only. Not tested on crime hot spot categories. |
| LLM GIS agents | An LLM calls GIS tools (possibly ArcGIS GWR or EHSA) | GISAgentBench, GeoAgentBench, GeoNatureAgent, NORA | They orchestrate the tools rather than replace them. The best agent solves about 33% of practitioner GIS tasks. |

## 3. By task

### 3.1 GWR-type regression and spatially varying coefficients

- **TabPFN for geospatial tabular data** (IJGIS 2026, [doi:10.1080/13658816.2026.2691066](https://doi.org/10.1080/13658816.2026.2691066); code [ruid7181/TabPFN-GSA](https://github.com/ruid7181/TabPFN-GSA)). The study finds TabPFN models spatial autocorrelation and process heterogeneity well, even though its prior has no geography. Geospatial sparse attention (GSA) gives nearby rows more context capacity at inference. Its synthetic benchmarks include GWR processes. **Closest prior work; the same result as this project's Phase 1.**
- **Kriging prior regression** ([arXiv 2509.09408](https://arxiv.org/abs/2509.09408), Computers and Electronics in Agriculture). Kriging predictions and variances are added as TabPFN features for soil mapping; residual spatial autocorrelation mostly disappears.
- **Spatially varying coefficient (SVC) model reviews** (Annals of GIS 2026, [doi:10.1080/19475683.2026.2714765](https://www.tandfonline.com/doi/full/10.1080/19475683.2026.2714765); Geographical Analysis, [doi:10.1111/gean.70070](https://onlinelibrary.wiley.com/doi/10.1111/gean.70070)). MGWR is unstable under high-frequency local variation and over-smooths sharp boundaries. Useful for choosing synthetic patterns that GWR handles badly.
- **New GWR variants** (attribute-similarity GWR, Annals AAG 2026; multi-type coefficient GWR with group lasso, J. Geographical Systems 2026; SGWR, IJGIS 2024). These are classic estimators, not foundation models, but they are fair extra baselines.
- **GeoShapley** ([arXiv 2312.03675](https://arxiv.org/abs/2312.03675); [2505.00591](https://arxiv.org/abs/2505.00591); [2504.12450](https://arxiv.org/abs/2504.12450)). Shapley values with a joint location term turn any ML model into GWR-like coefficient maps, and they also separate non-linear effects that MGWR misses. **A direct alternative to this project's finite-difference slopes;** worth running on the TabICLv2 fits.
- **Geographically weighted surrogate models** ([arXiv 2607.28655](https://arxiv.org/abs/2607.28655), Jul 2026). GWR and geographically weighted random forest on CDC PLACES for ten chronic conditions. Same data as this project's `places` set, so a published comparison point.
- **In-context kernel regression and GP-prior PFNs** ([arXiv 2602.02162](https://arxiv.org/abs/2602.02162); [2605.26713](https://arxiv.org/abs/2605.26713)). They show in-context learners can act as kernel or GP regressors. They support the idea of a GWR prior but do not implement one. No paper found pretrains a PFN on GWR, SAR or SLX processes.

### 3.2 Spatial classification

- The tabular FMs above handle classification directly, and in this project's tests they beat arcpy GWR Binary on Georgia, Clearwater and the 2024 vote.
- **Location embeddings for classification and regression.** PDFM ([arXiv 2411.07207](https://arxiv.org/abs/2411.07207)) reports state of the art on 27 US interpolation tasks with simple downstream models, and the authors state the embeddings and sample code are public. SatCLIP ([arXiv 2311.17179](https://arxiv.org/abs/2311.17179)) and AlphaEarth ([arXiv 2507.22291](https://arxiv.org/abs/2507.22291)) are the other common choices. Self-reported comparisons favor combining encoders (PDFM + SatCLIP; SatCLIP + AlphaEarth). **PDFM covers US counties, so it can be joined to the `places` and `election` sets directly.**
- Remote-sensing applications of TabPFN (crop structure from Sentinel-2, groundwater bicarbonate across China; 2026) show the pattern spreading, but they report accuracy only, with no local effects.

### 3.3 Hot spot analysis (Gi*)

- No foundation-model work found. Gi* is a closed-form statistic, so the practical question is forecasting the input values, then computing Gi*, which is this project's route.

### 3.4 Emerging Hot Spot Analysis and space-time forecasting

- **No paper found that forecasts EHSA categories,** with or without a foundation model.
- **Spatio-temporal foundation models:**
  - UniST ([arXiv 2402.11838](https://arxiv.org/abs/2402.11838)) and UrbanGPT ([arXiv 2403.00813](https://arxiv.org/abs/2403.00813)) report zero-shot results; UrbanGPT includes NYC and Chicago crime.
  - FactoST-v2 ([arXiv 2601.12083](https://arxiv.org/abs/2601.12083), code [CityMind-Lab/FactoST](https://github.com/CityMind-Lab/FactoST)) separates a temporal backbone from a light spatial adapter and claims zero-shot and few-shot gains.
  - NeoST ([arXiv 2607.16251](https://arxiv.org/abs/2607.16251), Jun 2026) is pretrained only on procedurally generated synthetic systems; no code or weights are stated.
  - Weights and licenses for these are mostly unclear or non-commercial.
- **Crime forecasting models trained per city:** ST-HSL ([arXiv 2204.08587](https://arxiv.org/abs/2204.08587), code LZH-YS1998/STHSL, Chicago and NYC grids) and ST-HHOL (ICLR 2026). They predict counts or occurrence, not Gi* categories, and need training. They are a fair "trained deep model" baseline for the Chicago cube.
- **ArcGIS itself** now runs third-party time-series foundation models on space-time cubes. The *Forecast Using Time Series Model* tool (GeoAI toolbox, ArcGIS Pro 3.5–3.7) takes a `.dlpk`, with Time-MoE as the documented example ([Esri docs](https://doc.esri.com/en/arcgis-pro/latest/tool-reference/geoai/using-third-party-time-series-forecasting-models-with-arcgis.html)). TimesFM 2.5 or Chronos-2 could be packaged the same way, so this project's forecast-then-EHSA route could run inside ArcGIS Pro.

## 4. Gaps this project can fill

1. **A GWR prior for in-context models.** No published model is pretrained on GWR, MGWR, SAR, SLX or Durbin processes with a loss on local coefficients. TabICLv2's open pretraining code plus GeoAggregator's generators make this feasible (plan step 4). NeoST shows synthetic-only pretraining can transfer to real data for spatio-temporal forecasting.
2. **EHSA category forecasting.** Still unpublished. This project has a NumPy EHSA that matches arcpy exactly and a forecast route; 12 origins × 6 crime types are running now.
3. **Count data.** None of the tabular FMs has a Poisson head. Tokyo mortality is the one real set where GWR wins.
4. **Honest comparison against arcpy.** Most GeoAI papers compare against their own GWR or MGWR implementation. This project shows that arcpy's prediction at new points differs from a local refit, and it publishes arcpy's own scores.

## 5. Suggested additions to the plan

| Idea | Effort | Where |
|---|---|---|
| Add PDFM (and SatCLIP) embeddings as columns for `places` and `election`; compare TabICLv2 with and without | small | step 3 |
| GeoShapley on TabICLv2 fits; compare its coefficient maps with GlobalGW slopes and GWR on the synthetic grid (known truth) | small | step 3 |
| TabPFN-GSA-style local attention in TabICLv2 | medium | step 3 (already listed) |
| ST-HSL as a trained deep baseline on the Chicago cube | medium | Phase 2 |
| Package TimesFM 2.5 / Chronos-2 as a `.dlpk` for *Forecast Using Time Series Model*, then run EHSA in ArcGIS on the forecast cube | medium | Phase 2, ArcGIS story |
| Synthetic GWR/SAR pretraining of TabICLv2 with a coefficient loss | large | step 4 (already listed) |

## 6. Caveats

- Most of these sources are 2025–2026 preprints. Results are self-reported, and several papers were checked only at the abstract level.
- One search summary said FactoST-v2 reports a spatially agnostic model (TimesFM) beating OpenCity zero-shot. The abstract does not say this, so it is not used here.
- Licenses: AlphaEarth, PDFM and the spatio-temporal FMs need a license check before any non-research use.

## Sources

- [TabPFN for geospatial tabular data and GSA (IJGIS 2026)](https://doi.org/10.1080/13658816.2026.2691066); [TabPFN-GSA code](https://github.com/ruid7181/TabPFN-GSA)
- [Kriging prior regression (arXiv 2509.09408)](https://arxiv.org/abs/2509.09408)
- [Review of spatially varying coefficient models (Annals of GIS 2026)](https://www.tandfonline.com/doi/full/10.1080/19475683.2026.2714765)
- [Evaluating SVC models across heterogeneity patterns (Geographical Analysis)](https://onlinelibrary.wiley.com/doi/10.1111/gean.70070)
- [Multi-type coefficient GWR with group lasso](https://link.springer.com/article/10.1007/s10109-026-00500-y); [Attribute-similarity GWR (Annals AAG)](https://www.tandfonline.com/doi/full/10.1080/24694452.2026.2716836); [SGWR (IJGIS 2024)](https://www.tandfonline.com/doi/full/10.1080/13658816.2024.2342319)
- [Geographically weighted surrogate models, CDC PLACES (arXiv 2607.28655)](https://arxiv.org/abs/2607.28655)
- [GeoShapley (arXiv 2312.03675)](https://arxiv.org/abs/2312.03675); [Explainable AI in spatial analysis (arXiv 2505.00591)](https://arxiv.org/abs/2505.00591); [Moran eigenvectors and GeoShapley (arXiv 2504.12450)](https://arxiv.org/abs/2504.12450); [Ensemble explainable GeoML (arXiv 2403.03328)](https://arxiv.org/abs/2403.03328)
- [In-context kernel regression (arXiv 2602.02162)](https://arxiv.org/abs/2602.02162); [Posterior predictive PFNs (arXiv 2605.26713)](https://arxiv.org/abs/2605.26713)
- [PDFM (arXiv 2411.07207)](https://arxiv.org/abs/2411.07207); [SatCLIP (arXiv 2311.17179)](https://arxiv.org/abs/2311.17179); [AlphaEarth Foundations (arXiv 2507.22291)](https://arxiv.org/abs/2507.22291); [LoCA (arXiv 2610.32894)](https://arxiv.org/abs/2610.32894); [SLED (arXiv 2608.06612)](https://arxiv.org/abs/2608.06612); [OSMGraphCLIP (arXiv 2606.08046)](https://arxiv.org/abs/2606.08046)
- [TabPFN for crop mapping (Remote Sensing 2026)](https://doi.org/10.3390/rs18111857); [TabPFN for groundwater bicarbonate (WRR 2026)](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2025WR042780)
- [UniST (arXiv 2402.11838)](https://arxiv.org/abs/2402.11838); [UrbanGPT (arXiv 2403.00813)](https://arxiv.org/abs/2403.00813); [FactoST-v2 (arXiv 2601.12083)](https://arxiv.org/abs/2601.12083); [NeoST (arXiv 2607.16251)](https://arxiv.org/abs/2607.16251)
- [ST-HSL crime prediction (arXiv 2204.08587)](https://arxiv.org/abs/2204.08587); [ST-HHOL (ICLR 2026)](https://proceedings.iclr.cc/paper_files/paper/2026/hash/e7b3e34d118d1fc6135b0bcbf3254d58-Abstract-Conference.html); [Deep learning crime prediction experiments (arXiv 2407.19324)](https://arxiv.org/abs/2407.19324)
- [Esri: third-party time-series models in ArcGIS Pro](https://doc.esri.com/en/arcgis-pro/latest/tool-reference/geoai/using-third-party-time-series-forecasting-models-with-arcgis.html); [How Emerging Hot Spot Analysis works](https://pro.arcgis.com/en/pro-app/latest/tool-reference/space-time-pattern-mining/learnmoreemerging.htm)
- [Survey of multimodal geospatial FMs (arXiv 2510.22964)](https://arxiv.org/abs/2510.22964); [GeoFM paradigm survey (arXiv 2607.12177)](https://arxiv.org/abs/2607.12177)
- [GISAgentBench (arXiv 2608.01645)](https://arxiv.org/abs/2608.01645); [GeoAgentBench (2026)](https://www.tandfonline.com/doi/full/10.1080/10095020.2026.2736957); [GeoNatureAgent (arXiv 2610.09112)](https://arxiv.org/abs/2610.09112)
