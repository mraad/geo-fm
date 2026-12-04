# Open-source fine-tuning and open GWR data: literature list

See also `docs/geofm-literature.md` (geospatial foundation models for GWR, classification, hot spots and EHSA).

Compiled 2026-12-02. Kumo selection and benchmark updated 2026-12-04. Licenses come from each repo's GitHub license field and each Hugging Face model card on that date. Check them again before any commercial use.

## 1. Why this list exists

The current stack can't go into commercial or production use:

| Model | Code | Weights |
|---|---|---|
| TabFM v1.0.0 (`../tabfm`) | Apache-2.0 | `tabfm-non-commercial-v1.0` |
| TimesFM 3.0 (`../timesfm`) | Apache-2.0 | `timesfm-non-commercial-license-v1.0` |
| TimesFM up to 2.5 | Apache-2.0 | **Apache-2.0** |

A model fine-tuned from either set of non-commercial weights inherits that restriction. To fine-tune for commercial use, you need a base model whose weights are open.

## 2. Tabular foundation models you can fine-tune

### December 4 selection for spatial classification and regression

**Select NVIDIA Kumo Tabular Large for the next frozen-model comparison.** NVIDIA publishes a classifier and a regressor for this size. The classifier returns class probabilities. The regressor returns numerical predictions. Both run locally. NVIDIA reports strong classification and regression benchmark results after pretraining on synthetic tables. The weights use OpenMDW-1.1. The training code uses Apache-2.0. The first frozen run beat ArcPy GWR on both real binary datasets overall. It lost four of five Clearwater folds and the synthetic binary grid. [Kumo benchmark and calibration](../results/kumo-s0/README.md) [Technical report](https://arxiv.org/abs/2611.23001) · [Model card and weights](https://huggingface.co/nvidia/Kumo-Tabular)

| Alternative | Reason to consider it |
| --- | --- |
| Mitra-v2 | The authors released the weights and fine-tuning code under Apache-2.0. The 77M-parameter model supports both tasks. The earlier Mitra model already performed well on Clearwater and election in this repository. Mitra-v2 needs its own evaluation. [Technical report](https://arxiv.org/abs/2609.04540) · [Earlier five-seed comparison](../results/p5-comparison.md) |
| TabPFN-3.5 | One checkpoint supports both tasks. The weight license restricts commercial use. A separate geospatial study of the TabPFN family evaluated regression on synthetic and real maps. Its findings support testing spatial context. Binary calibration on our maps remains an open question. [Technical report](https://storage.googleapis.com/prior-labs-tabpfn-public/reports/tabpfn-v3.5-report.pdf) · [Weight license summary](https://github.com/PriorLabs/TabPFN#license) · [Geospatial regression study](https://doi.org/10.1080/13658816.2026.2691066) |

The range-only pilot already beat ArcPy GWR on both real binary datasets overall. It lost two Clearwater folds and the synthetic logistic grid. For the first Kumo run, use the original predictors, coordinates, case IDs, and held-out folds. Save the probability of class 1. Score the raw probabilities with log loss. Inspect calibration by comparing predicted probability with observed frequency. Score the four continuous datasets with MAE. Use identical rows and scoring rules for Kumo, base TabICLv2, and ArcPy GWR. Report each seed separately. Test any distance weighting as a second experiment. [Pilot scores by fold](../results/tobler-ranges-s0/scores.csv)

| Model | Code / weights license | Tasks | Fine-tuning | Pretraining code | Notes |
|---|---|---|---|---|---|
| **TabICLv2** (Inria, ICML 2026) | BSD-3 / **BSD-3** (`jingang/TabICL`) | classification + regression | yes: `FinetunedTabICLClassifier/Regressor` (full PyTorch loop, AdamW) | yes: `pip install tabicl[pretrain]` | Best fit. Fully open, end to end. |
| **Mitra** (Amazon, NeurIPS 2025) | Apache-2.0 / **Apache-2.0** | classification + regression | yes: AutoGluon `{'MITRA': {'fine_tune': True}}` | no | 72M parameters, so cheap to fine-tune. Strongest on fewer than 5k rows and 100 features. |
| **TabDPT** (Layer6) | inference Apache-2.0, training repo custom TD Bank license / **Apache-2.0** | classification + regression | via training repo | yes (`TabDPT-training`) | Pretrained on real data. Read the training-repo license. |
| **TabPFN v2** (Prior Labs) | Apache-2.0 / "Prior Labs License" (Apache-2.0 + attribution; HF tag `other`) | classification + regression | `finetune_tabpfn_v2` (BSD-3, unmaintained); `tabpfn-extensions` | no | **v2.5, 2.6, 3 and 3.5 weights are non-commercial**, covering derivatives and outputs. |
| **nanoTabPFN** (AutoML Freiburg) | Apache-2.0 | classification only | n/a | yes (about 500 lines, one GPU, minutes) | For learning and for a from-scratch spatial prior. No regression. |

Papers: TabICL [arXiv 2502.05564](https://arxiv.org/abs/2502.05564), TabICLv2 [arXiv 2602.11139](https://arxiv.org/abs/2602.11139), Mitra [arXiv 2510.21204](https://arxiv.org/abs/2510.21204), TabDPT [arXiv 2410.18164](https://arxiv.org/abs/2410.18164), TabPFN-2.5 [arXiv 2511.08667](https://arxiv.org/abs/2511.08667), nanoTabPFN [arXiv 2511.03634](https://arxiv.org/abs/2511.03634), pretraining speedrun [arXiv 2606.03681](https://arxiv.org/abs/2606.03681).

Repos: [soda-inria/tabicl](https://github.com/soda-inria/tabicl), [autogluon/mitra-regressor](https://huggingface.co/autogluon/mitra-regressor), [layer6ai-labs/TabDPT-training](https://github.com/layer6ai-labs/TabDPT-training), [PriorLabs/TabPFN](https://github.com/PriorLabs/TabPFN), [automl/nanoTabPFN](https://github.com/automl/nanoTabPFN).

### Non-commercial weight evaluation

Both TabFM releases beat GWR on five of six real datasets. Version 1.1 improved on version 1.0 on all four real regression tasks. Version 1.0 had lower log loss on both real binary tasks. TabPFN-3.5 inference requires account license acceptance on gpu-host and remains unmeasured. [Research run and license details](../results/noncommercial-s0/README.md)

## 3. What the evidence says about fine-tuning

### One-day GPU host experiment with Google TabFM

The eight-GPU pilot finished on December 4 in 7 minutes 48 seconds. Validation plateaued at update 500 for all six workers. The trained scales beat ArcPy GWR on three of six real cases. The frozen full-context model had lower error on all eight real and synthetic cases. The run report records the loss curves, checkpoints, and spatial diagnostics. [GPU host training report](../results/tabfm-scales-s0/README.md)

**Train one scale factor per hidden channel in the final feed-forward block.** Start each scale at 1. During training, a scale can increase or decrease the contribution of its channel. Save one set of scales for TabFM 1.0 classification and one for TabFM 1.1 regression. These checkpoints had the lower errors within their respective task families in the seed-zero comparison. Treat that split as exploratory. Keep the research-use terms of the original weights. [Frozen results and checkpoint revisions](../results/noncommercial-s0/README.md)

**Literature basis.** Liu et al. introduced IA³, which learns vectors that scale activations in a frozen transformer. Their experiments used language models. This pilot tests a smaller, feed-forward-only version on geographic tables. LoCalPFN demonstrated that retrieving examples and adapting a tabular model to the retrieved context can work together. Its retrieval uses feature similarity. Our experiment uses map distance. GeoAggregator provides evidence for distance-biased attention on spatial regression. The effect on binary probability calibration is an open question. [IA³](https://arxiv.org/abs/2205.05638) · [LoCalPFN](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c40daf14d7a6469e65116507c21faeb7-Abstract-Conference.html) · [GeoAggregator](https://arxiv.org/abs/2502.15032)

**How Tobler’s Law enters the model.** Give each query 64 labeled training rows. Draw 48 without replacement with weights proportional to `exp(-distance / range)`. Draw 16 uniformly from the remaining rows to preserve information about the wider region. Use all available rows if fewer than 64 exist. Set the range to the distance to the 32nd nearest training point, with a positive floor for coincident points. Compute distance from projected coordinates. This rule favors nearby evidence and makes the neighborhood wider where observations are sparse. Save the sampled row IDs so each comparison uses identical evidence.

**What to retrain.** Use the repository’s synthetic map generator with separate training and validation seeds. Include maps with weak spatial dependence so the scales can also learn when local evidence adds little. Optimize binary log loss for classification and absolute error in training-standardized target units for regression. Use the differentiable PyTorch forward path. Before a long run, verify that unit scales reproduce the frozen prediction on identical context, that scale gradients are finite and nonzero, and that an optimizer step changes only the scales. Select checkpoints on synthetic validation maps. Lock them before scoring real maps. [Existing episode generator](../geofm/tobler.py)

| Wall time from start | GPU host work and stopping rule |
| --- | --- |
| 0–2 h | Verify the forward path for both tasks. Time 100 updates and a representative held-out fold per task, including context retrieval. Measure peak memory. |
| 2–16 h | Use six GPUs for two tasks at three learning rates (0.0001, 0.0003, 0.001). Use the other two for frozen context controls. Cap each training job at 4,000 updates or 14 hours, whichever comes first. Reduce the update count if the measured evaluation cost needs more time. |
| 16–24 h | Evaluate locked checkpoints across the eight seed-zero cases in parallel. Reserve time for ArcPy residual diagnostics and the report. At 24 hours, record completed cases and mark any missing cases explicitly. |

**How to judge the result.** Compare the existing frozen full-context model, the frozen model with sampled context, and the trained scales with the same sampled context. The last pair isolates the effect of retraining. Use ArcPy GWR as the reference on identical rows and spatial folds. Compare predictions with observed targets. Report pooled and per-fold log loss or MAE, binary calibration, and ArcPy eight-neighbor residual Moran’s I. Also report error by distance to the nearest training point. A recent reanalysis of five spatial prediction contests found that model differences were most apparent far from observations. [Spatial prediction contests, November 2026 preprint](https://arxiv.org/abs/2611.41317)

**Decision.** The first target is Clearwater. Frozen TabFM 1.0 scored 0.59981 log loss and GWR scored 0.59348. A score below 0.59348 closes that gap on the recorded split. Compare the result with the frozen context control before crediting the scales. Publish losses on election, the synthetic logistic grid, and each regression case alongside gains. Confirm a promising result on another saved split before changing the default. The 24-hour limit is a compute budget. Adapter throughput and end-to-end runtime still require measurement.

- **Fine-tuning is not always better.** The first large study of tabular-FM fine-tuning, covering TabPFN, TabICL, TabDPT and others, compares zero-shot, meta-learning, full SFT and LoRA. Full SFT helps on large datasets and overfits small ones. [arXiv 2601.09654](https://arxiv.org/abs/2601.09654)
- **TabICL degrades under full SFT; TabPFN gains.** Parameter-efficient methods reach close to full fine-tuning. The study also introduces the TabTune library. [arXiv 2511.02802](https://arxiv.org/abs/2511.02802)
- **TabPFNv2 fine-tunes are often unstable** on real datasets. [Rubachev et al., arXiv 2506.08982](https://arxiv.org/abs/2506.08982)
- **LoCalPFN: retrieve kNN neighbours as the context, then fine-tune end to end.** This is the GW-TabFM idea with training added, and it set a new state of the art on 95 OpenML datasets. It is the strongest evidence that local context works *once the model is fine-tuned for it*. Zero-shot, our Phase 1 found the opposite. [arXiv 2406.05207](https://arxiv.org/abs/2406.05207), NeurIPS 2024; code [layer6ai-labs/LoCalPFN](https://github.com/layer6ai-labs/LoCalPFN) (no license file)
- **Knowledge-informed fine-tuning of small tabular FMs.** [arXiv 2606.30258](https://arxiv.org/abs/2606.30258)
- **TuneTables** (prompt tuning, Apache-2.0): [penfever/TuneTables](https://github.com/penfever/TuneTables).

## 4. Spatial work built on tabular FMs

| Work | Idea | Code | Base weights |
|---|---|---|---|
| **TabPFN-GSA**, IJGIS 2026 ([DOI 10.1080/13658816.2026.2691066](https://doi.org/10.1080/13658816.2026.2691066)) | Geospatial sparse attention: grid-based local context plus selected far points, with no weight change. Up to about 70k rows. Tested on 42 synthetic (GWR-type) and 4 real datasets. | MIT, [ruid7181/TabPFN-GSA](https://github.com/ruid7181/TabPFN-GSA) | TabPFN (current default weights are non-commercial). The idea can be ported to TabICL. |
| **Kriging prior regression (KpR)** ([arXiv 2509.09408](https://arxiv.org/abs/2509.09408)) | Ordinary-kriging prediction and variance as extra TabPFN features. About +30% R² over ML without spatial context (soil). | paper | TabPFN |
| **GeoAggregator**, AAAI 2025 ([arXiv 2502.15032](https://arxiv.org/abs/2502.15032)) | Small transformer for geospatial tabular regression: Gaussian-biased local attention plus global position. Trained per dataset; runs on a laptop. | MIT, [ruid7181/GeoAggregator](https://github.com/ruid7181/GeoAggregator) | its own (small) |
| GeoAggregator efficiency + GeoShapley ([arXiv 2507.17977](https://arxiv.org/abs/2507.17977)) | Speedups and explanations | separate repo | |
| **GNNWR / GTNNWR**, GMD 2024 ([gmd-17-8455-2024](https://gmd.copernicus.org/articles/17/8455/2024/)) | A neural network learns the GWR weight matrix; GTNNWR adds time. Trained per dataset. | `pip install gnnwr` (license not verified) | n/a |
| "Beyond IID: how general are tabular FMs?" ([arXiv 2606.30410](https://arxiv.org/abs/2606.30410)) | Tabular FMs under non-IID (including spatial) shift | | |
| Spatial prediction contests revisited ([arXiv 2611.41317](https://arxiv.org/abs/2611.41317)) | TabPFN v2, TabPFN-3.5 and TabICLv2 on 30 years of spatial prediction contests | | |

From the earlier review (in the plan; not re-checked today): WeightedPFN, sample-weighted ICL ([arXiv 2611.29789](https://arxiv.org/abs/2611.29789)); KernelICL, a kernel-weighted label average ([arXiv 2602.02162](https://arxiv.org/abs/2602.02162)); AGWNN ([arXiv 2504.03734](https://arxiv.org/abs/2504.03734)); TimesFM neighbour blending versus covariates ([arXiv 2511.05179](https://arxiv.org/abs/2511.05179)).

**Gap still open:** none of these work trains spatially varying coefficients (GWR-style local slopes) into an open tabular FM. TabPFN-GSA and LoCalPFN come closest on the context side; neither reports coefficient recovery.

## 5. Time-series foundation models with open weights

| Model | Weights license | Covariates | Fine-tuning |
|---|---|---|---|
| **TimesFM 2.5** (200M) | Apache-2.0 | yes (XReg) | official HF Transformers + PEFT (LoRA) example in `timesfm-forecasting/examples/finetuning/` |
| **Chronos-2** (Amazon) ([arXiv 2510.15821](https://arxiv.org/abs/2510.15821)) | Apache-2.0 | yes: past, future and cross-series | yes (chronos-forecasting, Apache-2.0) |
| **Granite TTM r2** (IBM) | Apache-2.0 | yes (exogenous) | yes (granite-tsfm, Apache-2.0); small |
| **Toto** (Datadog) | Apache-2.0 | | training library Apache-2.0 |
| Moirai 2.0 (Salesforce) ([arXiv 2511.11698](https://arxiv.org/abs/2511.11698)) | **CC-BY-NC-4.0**: avoid | no | uni2ts |
| TimesFM 3.0 | **non-commercial**: avoid for production | | |

For Phase 2, TimesFM 2.5 or Chronos-2 replaces TimesFM 3.0 without a license problem. Chronos-2's cross-series covariates are a natural fit for the spatial-lag series.

## 6. Hot spot forecasting (temporal)

No pretrained or foundation model forecasts Emerging Hot Spot categories; that gap is still open. Nearby trained-per-city work:
- ST-ResNet + LSTM crime hot spots, Sci Rep 2025 ([PubMed 41258434](https://pubmed.ncbi.nlm.nih.gov/41258434/))
- Mobility + ConvLSTM, J Quant Criminol 2025 ([arXiv 2509.20913](https://arxiv.org/abs/2509.20913))
- FlexiCrime point process ([arXiv 2411.01134](https://arxiv.org/abs/2411.01134))
- Informer + ST-GCN on Chicago ([MDPI BDCC 9(7):179](https://mdpi.com/2504-2289/9/7/179))
- ACSAformer ([Frontiers 2025](https://www.frontiersin.org/journals/physics/articles/10.3389/fphy.2025.1596987/epub))
- HERALD crash-hotspot emergence ([arXiv 2607.24168](https://arxiv.org/abs/2607.24168))

## 7. Open data for GWR and spatial classification

Already in geo-fm: Georgia (159), NorthSea wells (5,817), Chicago burglary (273 beats × 108 months).

| Dataset | Rows | Task | Source | License | Why |
|---|---|---|---|---|---|
| **Tokyo mortality** | 262 | count (Poisson GWR) | `pysal/mgwr` `mgwr/tests/tokyo/` (with reference GWR results) | BSD-3 repo | Count GWR reference; replaces arcpy GWR Count |
| **Clearwater landslides** | 239 | binary (logistic GWR) | `pysal/mgwr` `mgwr/tests/clearwater/` (with reference results) | BSD-3 repo | Binary GWR reference; replaces arcpy GWR Binary |
| GeoAggregator set: Seattle house prices, PM2.5, US SDOH 2014, plus synthetic GWR/SL/SLX/Durbin generators | 1k–tens of k | regression | [ruid7181/GeoAggregator `data/`](https://github.com/ruid7181/GeoAggregator) | MIT repo | Same benchmarks as TabPFN-GSA; the generators widen a pretraining prior |
| TabPFN-GSA real set: air pollution, 2020 US county election, housing, neighbourhood poverty (about 70k) | 1k–70k | regression | figshare (linked from the IJGIS paper) | see figshare | Direct comparison with TabPFN-GSA |
| libpysal examples: Baltimore, Columbus, NCOVR/South (US county homicide), Elections, AirBnB (Chicago), Houston, NYC, Guerry, Police and more | 49–3,085 | regression / count / binary | `libpysal.examples` | BSD-3 package; varies by dataset | Classic spatial-econometrics benchmarks |
| **CDC PLACES** county / tract + **ACS** covariates | 3,143 / about 73k | regression; binary by threshold | [data.gov PLACES](https://catalog.data.gov/dataset/places-county-data-gis-friendly-format-2025-release-ddbcc), Census ACS | public domain | Large, national, used in MGWR obesity work (Oshan et al.) |
| **MEDSL county presidential returns 2000–2024** | about 3,100 × 7 elections | binary (winner) / regression (share) | [Harvard Dataverse doi:10.7910/DVN/VOQCHQ](https://electionlab.mit.edu/data) | CC0 (guestbook download) | Classic MGWR voting case; also space-time |
| **King County house sales** 2014–15 | 21,613 | regression | Kaggle / CRAN `KingCountyHouses`; in [OBSR](https://arxiv.org/abs/2510.05879) | CC0 (Kaggle copy) | Standard spatial ML benchmark |
| **Inside Airbnb** (many cities) | 10k–100k per city | regression | [insideairbnb.com](https://insideairbnb.com/get-the-data/) | CC BY 4.0 | Multi-city, so it tests transfer |
| **HM Land Registry Price Paid** | millions | regression, space-time | [gov.uk](https://www.gov.uk/government/statistical-data-sets/price-paid-data-downloads) | OGL v3 (address fields restricted) | Large; geocode by postcode |
| **HouseTS** (Zillow/Redfin ZIP × month) | about 30k ZIPs × months | space-time regression | [arXiv 2506.00765](https://arxiv.org/abs/2506.00765) | check | Space-time (Phase 3) |
| California housing (1990 census) | 20,640 | regression | scikit-learn | public | Quick sanity benchmark |
| Meuse soil zinc | 155 | regression | R `sp` / gstat | GPL package | Classic geostatistics; compare with kriging |
| Other city crime portals (NYC, LA, SF) | cells × months | hot spot cube | city open-data portals | mostly public domain / open | More crime types for Phase 2 |

Note: the Tokyo and Clearwater folders ship mgwr's own GWR outputs. With them, the Binary and Poisson baselines can be checked without arcpy, as gwr-cuda already does for Gaussian GWR against Georgia.

## 8. Recommended path (if fine-tuning goes ahead)

1. **Re-baseline zero-shot on open weights first.** Swap TabFM for TabICLv2 and Mitra, and TimesFM 3.0 for TimesFM 2.5 or Chronos-2. Re-run Phase 1 and Phase 2 unchanged. If they match TabFM, the license problem is solved with no training.
2. **Widen the real data** to at least 8 datasets: Tokyo, Clearwater, the GeoAggregator set, PLACES, MEDSL and King County. Score against the GWR results from mgwr/gwr-cuda.
3. **Cheap adaptation before full training:**
   - port the GSA local attention to TabICL, with no weight change
   - add KpR kriging features
   - fine-tune LoCalPFN-style on kNN contexts, with LoRA or few steps; TabICL degrades under full SFT
4. **Only then a spatial prior:** continue pretraining TabICLv2 with its open pretraining code on a mix of GWR, MGWR, SAR, SLX and Durbin synthetic processes (GeoAggregator's generators plus `geofm.data`). Add a loss on local slopes so the model learns GWR coefficients directly; no published work has done this. A 72M Mitra-size or a nanoTabPFN-size model fits the Sparks.
5. **Gate:** keep the trained model only if it beats zero-shot TabICLv2 and GWR on held-out *real* datasets, not on the synthetic prior it was trained on.

### Shared backbone and spatial logistic comparison

One TabDPT v1.3 checkpoint beat ArcPy GWR on 37 of 40 pooled scores by itself and 40 of 40 with a fixed spatial logistic component. The TabICLv2 hybrid also won all 40. A distance-weighted logistic fit accounts for most of the gain on the synthetic binary grid. The report covers the alternative shared-transformer architecture in TabDPT and four public datasets for external testing. [Benchmark and literature](../results/tabicl-spatial-logit/README.md) · [External data](datasets.md#four-external-tests-for-the-gwr-comparison)
