# Non-commercial TabFM weights compared with ArcPy GWR

Google TabFM 1.0 and 1.1 both beat ArcPy GWR on five of six real datasets. GWR retained lower binary log loss on Clearwater and the synthetic logistic grid. TabFM 1.0 gave the lowest election log loss of the five models in this comparison. TabFM 1.1 reduced error relative to 1.0 on all four real regression datasets. A change of weight license or model version did not resolve the harder binary cases.

## Weights and research use

| Weight release | Hugging Face revision | Run status |
| --- | --- | --- |
| Google TabFM 1.0.0 PyTorch | `77cb9cc1b4fd3a9c77fbb9552c218200bb4dab83` | Completed classification and regression. |
| Google TabFM 1.1.0 PyTorch | `d7cfd3b8d184d7c8fed4210aeba9e1c967d45f2a` | Completed classification and regression. |
| Prior Labs TabPFN-3.5 | `06bf2ba35c80a92a3b9abb436b99cf49e7a0365e` | Downloaded the default checkpoint. The local runtime required account license acceptance and a token before inference. No scores. |

This is an internal non-commercial research comparison. Google's model weights have the TabFM Non-Commercial License v1.0. The license restricts commercial and production use of the model and its outputs. Prior Labs publishes separate terms for TabPFN-3.5. This directory contains predictions and evaluation records. The weights remain in the model cache on gpu-host. [Google weight license](https://huggingface.co/google/tabfm-1.0.0-pytorch/blob/main/LICENSE) · [TabFM 1.1 model card](https://huggingface.co/google/tabfm-1.1.0-pytorch) · [Prior Labs weight license](https://huggingface.co/Prior-Labs/tabpfn_3_5/blob/main/LICENSE)

## Paired prediction results

Eight gpu-host GPUs evaluated the same seed-zero case CSVs as the frozen Kumo and base TabICLv2 pilots. Each task used a frozen checkpoint, one estimator, and estimator seed 0. The models used planar coordinates and the case predictors. The training rows supplied the target values. Each test row received one held-out prediction. This run used the library defaults for remaining preprocessing and prediction settings. The older Phase 5 results used a different benchmark recipe.

| Dataset | Metric | ArcPy GWR | Base TabICLv2 | Kumo Large | TabFM 1.0 | TabFM 1.1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Clearwater landslides | Log loss | 0.59348 | 0.57860 | 0.59128 | 0.59981 | 0.61805 |
| County election winner | Log loss | 1.79099 | 0.24409 | 0.23099 | 0.22325 | 0.23244 |
| PLACES obesity | MAE | 2.20973 | 2.05902 | 2.01197 | 2.01584 | 1.98366 |
| PM2.5 | MAE | 13.90865 | 6.35839 | 6.94332 | 6.42058 | 6.14754 |
| SDOH poverty | MAE | 5.11713 | 3.83943 | 3.91228 | 4.29074 | 4.17663 |
| Seattle log house price | MAE | 0.07484 | 0.06728 | 0.06594 | 0.07136 | 0.06942 |
| Synthetic logistic grid | Log loss | 0.37125 | 0.38169 | 0.38181 | 0.38653 | 0.38662 |
| Synthetic continuous grid | MAE | 0.78401 | 0.53424 | 0.50285 | 0.53658 | 0.55441 |

Lower scores indicate better predictions. Each score pools the held-out rows from five folds. Each TabFM version beat GWR on one Clearwater fold and lost the other four. GWR won all five synthetic binary folds. The new run measured one spatial split. [Per-fold scores and differences](scores.csv) · [Probability calibration by bin](calibration.csv)

<img src="../../docs/img/noncommercial-binary.png" width="690" alt="Binary log loss by dataset. TabICLv2 leads on Clearwater, TabFM 1.0 leads on election, and ArcPy GWR leads on the synthetic grid.">

*Figure 1. A point farther left indicates lower log loss. Each panel has its own horizontal scale.*

## Spatial error clustering

ArcPy on win-workstation (ArcGIS Pro 3.7.3) computed Global Moran’s I for each residual field using the same eight nearest neighbors. Higher positive values indicate stronger clustering of nearby errors. Every GWR statistic matched the saved reference. In SDOH, TabFM 1.0 had lower MAE than GWR but stronger residual clustering. [ArcPy diagnostic outputs](moran/)

| Dataset | ArcPy GWR | TabFM 1.0 | TabFM 1.1 |
| --- | ---: | ---: | ---: |
| clearwater | 0.1496 | 0.1153 | 0.0993 |
| election | 0.2603 | 0.1506 | 0.1659 |
| places | 0.4088 | 0.3373 | 0.3220 |
| pm25 | 0.7869 | 0.5537 | 0.5336 |
| sdoh | 0.1427 | 0.1504 | 0.1160 |
| seattle | 0.4275 | 0.2400 | 0.3014 |

## Reference and reproduction

The prediction reference is the saved ArcPy GWR output from ArcGIS Pro 3.8.1. Case digests match the earlier runs. Scores were recomputed after a one-to-one join on row and fold. The class 1 probability supplies the binary score. The estimator's point prediction supplies the regression score.

The gpu-host environment used Python 3.12, PyTorch 2.14.1+cu130, tabfm 1.0.1, and tabpfn 10.3.0. For TabFM 1.1, the installed library lacked a version-specific loader. The runner used Google's released configuration with the library's TabFM constructor. It required an exact state-dictionary match, including all parameter names and shapes. This verifies weight compatibility. Numerical parity with a separate 1.1 reference implementation remains unverified.

1. Select the model cache from the project root.

   ```sh
   export HF_HOME="$PWD/hf"
   ```

2. Score the TabFM 1.0 Clearwater classifier.

   ```sh
   nc-env/bin/python -m geofm.bench_noncommercial --model tabfm10 --task binary \
     --out /tmp/nc-evaluation results/arcpy_cases/clearwater_binary_s0.csv
   ```

3. Score the TabFM 1.1 PLACES regressor.

   ```sh
   nc-env/bin/python -m geofm.bench_noncommercial --model tabfm11 --task continuous \
     --out /tmp/nc-evaluation results/arcpy_cases/places_continuous_s0.csv
   ```

The output contains a CSV with predictions and residuals and a JSON with the input digest and scores. The `tabpfn35` option requires credentials from an authorized Prior Labs account. [Evaluation runner](../../geofm/bench_noncommercial.py)
