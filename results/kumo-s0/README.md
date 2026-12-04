# Frozen Kumo Large compared with ArcPy GWR

Kumo Large achieved lower pooled prediction error than ArcPy GWR on all six real datasets. It improved on base TabICLv2 for the election, PLACES obesity, and Seattle house prices. The base model achieved lower error on Clearwater landslides, PM2.5, and SDOH poverty. Keep both models in the comparison. The first Kumo run gives insufficient evidence to replace the base model for binary classification.

## Model selection

NVIDIA publishes Kumo Large classifier and regressor weights under OpenMDW-1.1. The authors report strong results on general tabular benchmarks. This experiment measures transfer to held-out spatial regions. Mitra-v2 remains an Apache-2.0 alternative. TabPFN-3.5 offers a single checkpoint for both tasks under noncommercial weight terms. [Literature review](../../docs/literature.md) · [Kumo paper](https://arxiv.org/abs/2611.23001) · [Kumo weights](https://huggingface.co/nvidia/Kumo-Tabular)

## Test conditions

Eight GPUs on gpu-host processed eight independent datasets. Each case used the five saved seed-zero spatial folds. For each query, the frozen model received numerical predictors and planar coordinates. The runner converted coordinates to meters. Only reference rows supplied target values.

The run used one estimator per fold and float16 autocast. This measures single-estimator performance. The model card also shows an eight-estimator configuration. Neither task used fine-tuning, a Tobler distance penalty, or post-hoc calibration. Binary predictions use the output column for class 1. Regression predictions use the median quantile, q500.

The prediction reference is ArcPy GWR from ArcGIS Pro 3.8.1. Each comparison uses the same case CSV, row IDs, and fold IDs. The evaluator recomputed all scores against observed targets. Dataset scores pool rows across folds. The base comparator is the unmodified TabICLv2 checkpoint from the earlier pilot.

| Dataset | Metric | ArcPy GWR | Base TabICLv2 | Kumo Large |
| --- | --- | ---: | ---: | ---: |
| Clearwater landslides | Log loss | 0.5935 | 0.5786 | 0.5913 |
| County election winner | Log loss | 1.7910 | 0.2441 | 0.2310 |
| PLACES obesity | MAE | 2.2097 | 2.0590 | 2.0120 |
| PM2.5 | MAE | 13.9086 | 6.3584 | 6.9433 |
| SDOH poverty | MAE | 5.1171 | 3.8394 | 3.9123 |
| Seattle log house price | MAE | 0.07484 | 0.06728 | 0.06594 |
| Synthetic binary grid | Log loss | 0.3712 | 0.3817 | 0.3818 |
| Synthetic continuous grid | MAE | 0.7840 | 0.5342 | 0.5028 |

Lower values indicate better predictions. Kumo won only Clearwater fold 4 against GWR. Its gain in that fold was large enough to give it a small pooled advantage. GWR also retained the lowest log loss on the synthetic binary grid. [Scores for every fold](scores.csv) · [Held-out predictions](evaluation/kumo/)

## Binary probability calibration

Calibration measures whether predicted probabilities agree with observed frequencies. The figure groups held-out predictions into ten equal-width probability bins. Each point gives the mean predicted probability and observed frequency in one occupied bin. The dashed line marks exact agreement.

<img src="../../docs/img/kumo-calibration.png" width="640" alt="Calibration on Clearwater and election. Several middle-probability bins on Clearwater lie above the diagonal for Kumo.">

Kumo underestimated landslide frequency in several middle bins. In the 0.4 to 0.5 bin it assigned an average probability of 0.451. Landslides occurred in 27 of 37 cases (0.730). Only two predictions fell in the highest bin. Single-bin estimates from small samples can vary substantially. The CSV includes counts for Kumo, base TabICLv2, and ArcPy GWR. [Calibration data](calibration.csv)

## Spatial error clustering

ArcGIS Pro 3.7.3 on win-workstation computed Global Moran’s I using eight nearest neighbors. On all six real datasets, Kumo had less positive residual clustering than GWR. Every repeated GWR result matched the saved ArcPy reference. [ArcPy diagnostic outputs](moran/)

| Dataset | Kumo residual I | GWR residual I |
| --- | ---: | ---: |
| clearwater | 0.1031 | 0.1496 |
| election | 0.1669 | 0.2603 |
| places | 0.3481 | 0.4088 |
| pm25 | 0.6085 | 0.7869 |
| sdoh | 0.0831 | 0.1427 |
| seattle | 0.2695 | 0.4275 |

A version smoke test reproduced all 12 Kumo and GWR residual diagnostics on WinVM with ArcGIS Pro 3.8.1. Fresh GWR fits on 3.7.3 and 3.8.1 gave identical continuous predictions and a maximum binary probability difference of 5.11 × 10⁻¹⁵. [ArcPy version smoke test](../arcgis-version-smoke/README.md)

## Reproduce the frozen run

The GPU environment used Python 3.12, PyTorch 2.14.1+cu130, and structured-data-models 0.3.0. The downloaded NVIDIA checkpoint revision was `3c3e10bbdb590ace29e7026847f92db3c603096d`. Use the repository root as the working directory. Each command below scores one case.

1. Score the Clearwater classifier.

   ```sh
   CUDA_VISIBLE_DEVICES=0 kumo-env/bin/python -m geofm.bench_kumo --task binary \
     --out /tmp/kumo-s0 results/arcpy_cases/clearwater_binary_s0.csv
   ```

2. Score the PLACES regressor.

   ```sh
   CUDA_VISIBLE_DEVICES=1 kumo-env/bin/python -m geofm.bench_kumo --task continuous \
     --out /tmp/kumo-s0 results/arcpy_cases/places_continuous_s0.csv
   ```

The runner writes one row-level CSV and one score JSON per case. The JSON includes the input SHA-256 digest. Further runs can test additional fold seeds or distance weighting. This run measures one spatial split. [GPU evaluation code](../../geofm/bench_kumo.py)
