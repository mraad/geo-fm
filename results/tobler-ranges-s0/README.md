# Spatial prediction with seven learned distance ranges

The range-only model had lower prediction error than ArcPy geographically weighted regression (GWR) on all six real datasets. It had lower error on 28 of the 30 individual test folds. GWR had lower error on Clearwater folds 1 and 3. On the synthetic grid, the range-only model won the regression test. GWR won the binary classification test.

The base model answers a second question. How much did the seven learned ranges add? The range-only model improved the election and PLACES scores. The base model had lower error on the other four real datasets. **Keep the base model as the default for prediction.** Use the ArcPy results as the reference for each comparison.

## Models and outputs

| Term | Meaning in this report |
| --- | --- |
| Base model | A pretrained TabICLv2 classifier or regressor. It receives coordinates and other predictors. Its weights stay fixed. |
| Range-only model | The same base model with seven additional distance parameters. Only these parameters change during training. The classifier and regressor have separate parameters. |
| ArcPy GWR | The ArcGIS Pro implementation of GWR. It fits local equations. Each equation gives nearby training locations more weight. The predictors in an equation share a neighborhood size. |
| MGWR | Multiscale geographically weighted regression. It can select a different neighborhood size for each predictor. The pilot has no MGWR scores. |
| Reference row | A location with coordinates, predictor values, and a known target. |
| Query row | A location where the model must predict the target. |
| Residual | The observed target minus the prediction. A positive residual means the model predicted too low. |

The regression model predicts a number. For example, it predicts county obesity prevalence in percentage points. The binary classifier predicts the probability of class 1. For the election dataset, class 1 means that the Republican candidate won the county.

## How distance changes a prediction

Tobler’s law gives the model a starting assumption. Nearby locations often have similar conditions. For example, two wells can have similar readings because they share an aquifer. Proximity alone cannot establish that one well caused the reading at the other.

An attention head assigns weights to reference rows. For seven heads in the final attention block, the model subtracts **distance / range** from the attention score. Both quantities use meters. Before the model normalizes the weights, this change multiplies the weight by **exp(−distance / range)**. The eighth head has a distance multiplier of 1 at every distance.

<img src="../../docs/img/tobler-distance.png" width="600" alt="Distance multiplier falls to 37 percent at one range and 14 percent at two ranges.">

*Figure 1. Distance multiplier for one attention head.*

For a range of 5 km, an otherwise identical reference row at 5 km retains about 37% of its original weight before normalization. At 10 km it retains about 14%. The model has no hard cutoff at 5 km. The final attention weight also depends on the row features and the other reference rows.

| Range in km | Head 1 | Head 2 | Head 3 | Head 4 | Head 5 | Head 6 | Head 7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial value | 1.00 | 3.16 | 10.00 | 31.62 | 100.00 | 316.23 | 1000.00 |
| Selected classifier | 1.28 | 3.32 | 11.03 | 50.99 | 151.13 | 365.17 | 866.70 |
| Selected regressor | 1.06 | 3.23 | 9.54 | 33.28 | 99.82 | 321.14 | 998.49 |

Each row of learned ranges comes from the selected checkpoint. Each range belongs to an attention head. It applies across the datasets for that task. An MGWR bandwidth belongs to a predictor and has a different interpretation. [Saved checkpoints](checkpoints/)

## Training design

The training host was `gpu-host`. It has eight RTX PRO 6000 Blackwell GPUs. The pilot used one GPU for classification and one for regression. The `ranges` variant freezes the output layer and all other pretrained weights. It learns the logarithm of each range so that the range stays positive. The earlier `both` variant also updated the final attention block. [Training implementation](../../geofm/tobler.py) · [Earlier experiment](../tobler-s0/README.md)

Each training update uses one synthetic map with 192 locations and 3 to 11 predictors. A random direction defines one edge of the map. The model uses 144 reference rows to predict the 48 rows in the strip along that edge. It sees each query row’s coordinates and predictors. Only the reference rows supply target values.

| Map type | Signal in the training target |
| --- | --- |
| Smooth variation | The target changes smoothly with position. |
| Local predictor effect | Position changes the strength and sign of one predictor’s contribution. |
| Boundary | The target changes abruptly across a line. |
| No spatial signal | Only the ordinary predictors determine the underlying signal. |

Each task used 128 updates, with 32 maps of each type. Continuous targets include random noise. Binary targets are samples from the probability given by the logistic function. The classifier uses cross-entropy loss. The regressor uses quantile loss. The evaluator takes the median of the predicted quantile values for its point prediction.

The optimizer was AdamW. The learning rate for the ranges was 0.01. The trainer checked eight fixed validation maps every 16 updates. It saved the checkpoint with the lowest mean validation loss. It selected update **128** for classification and update **32** for regression. The real datasets took no part in checkpoint selection.

## ArcPy reference and test conditions

The prediction reference is the saved GWR output from **ArcGIS Pro 3.8.1**. GWR used an adaptive bisquare neighborhood. Golden search selected the number of neighbors. The runner records the selected neighborhood and any fallback predictions in the case metadata. [GWR runner](../../arcpy/run_gwr.py) · [Saved ArcPy outputs](../arcpy/)

Each real case uses seed 0 and five spatial folds. For each fold, the model uses the other four folds as reference rows. It predicts every row in the test fold. Each row receives one held-out prediction. The evaluator matches the models by case, row ID, and fold. The case digest identifies the exact input CSV. Dataset scores pool the held-out rows. A large fold therefore contributes more rows than a small fold.

The case CSV stores planar coordinates in kilometers. The evaluator converts them to meters for the distance calculation. It scales coordinates and other input features with statistics from the reference rows. The model uses the meter coordinates for distance even after it scales the input features. [Dataset descriptions](../../docs/datasets.md) · [Evaluation implementation](../../geofm/bench_tobler.py)

## Prediction error

**Mean absolute error (MAE)** is the average size of a prediction error in target units. An observed obesity prevalence of 30% and a prediction of 32% give an absolute error of 2 percentage points. Seattle uses log house price as its target.

**Log loss** measures the quality of a probability prediction. If a landslide occurs, a forecast of 90% gives a loss of about 0.11. A forecast of 10% gives a loss of about 2.30. For both metrics, lower values indicate better predictions. Compare values within the same dataset.

| Dataset | Metric | ArcPy GWR | Base model | Range-only model | Range-only minus GWR |
| --- | --- | ---: | ---: | ---: | ---: |
| Clearwater landslides | Log loss | 0.59348 | 0.57860 | 0.57893 | −0.01455 |
| County election winner | Log loss | 1.79099 | 0.24409 | 0.24285 | −1.54814 |
| PLACES obesity | MAE | 2.20973 | 2.05902 | 2.04962 | −0.16011 |
| PM2.5 | MAE | 13.90865 | 6.35839 | 6.61170 | −7.29695 |
| SDOH poverty | MAE | 5.11713 | 3.83943 | 3.94849 | −1.16863 |
| Seattle log house price | MAE | 0.07484 | 0.06728 | 0.06772 | −0.00712 |
| Synthetic binary grid | Log loss | 0.37125 | 0.38169 | 0.38113 | +0.00988 |
| Synthetic continuous grid | MAE | 0.78401 | 0.53424 | 0.53509 | −0.24892 |

Differences use unrounded scores. A negative difference favors the range-only model. [Scores for each fold](scores.csv) · [Row-level predictions](evaluation/ranges/)

<img src="../../docs/img/tobler-score-change.png" width="640" alt="Error fell against GWR on six datasets. Against the base model, error fell on election and PLACES only.">

*Figure 2. Percentage change in error for the range-only model. Each panel has its own horizontal scale. Bars to the left indicate lower error.*

PM2.5 shows why both comparisons matter. The range-only model reduced MAE from 13.91 to 6.61 relative to GWR. The base model achieved 6.36 with the same test rows. For PLACES, the learned ranges reduced MAE from 2.059 to 2.050 relative to the base model. That gain was about 0.009 percentage points of obesity prevalence.

## Spatial clustering of prediction errors

ArcGIS Pro **3.7.3** on `win-workstation` computed Global Moran’s I. ArcPy used one matrix of eight nearest neighbors per dataset for both residual fields. For classification, the residual is the observed class (0 or 1) minus the predicted probability of class 1. For regression, it is the observed value minus the predicted value.

A positive Moran’s I indicates that neighboring locations tend to have similar residuals. For example, a model can predict too low in several adjacent counties. A lower positive index means weaker clustering under the same neighbor definition.

<img src="../../docs/img/tobler-residuals.png" width="610" alt="Paired residual indices. The range-only value is lower than the GWR value on each of the six datasets.">

*Figure 3. Global Moran’s I for held-out residuals. Each pair uses the same locations and spatial weights.*

| Dataset | GWR residual I | Range-only residual I |
| --- | ---: | ---: |
| Clearwater | 0.1496 | 0.0983 |
| Election | 0.2603 | 0.1845 |
| PLACES | 0.4088 | 0.2998 |
| PM2.5 | 0.7869 | 0.5264 |
| SDOH | 0.1427 | 0.1029 |
| Seattle | 0.4275 | 0.3270 |

All six range-only residual fields retained positive spatial autocorrelation (p < 0.001). Each GWR result matched the saved ArcPy diagnostic. These p-values apply to clustering within each residual field. They do not test the difference in prediction error between two models. [ArcPy statistics for each case](moran/)

## Reproduce a prediction score

Use the repository root as the working directory. The GPU environment uses Python 3.12, CUDA PyTorch, pandas, and `tabicl==2.2.1`. The commands below use the repository checkpoint paths. The original training directory on `gpu-host` is the project directory. In that directory, use `--checkpoints range-run/checkpoints` for the selected checkpoints. Each checkpoint identifies its required upstream TabICLv2 weights.

1. Activate the project environment on `gpu-host`.

   ```sh
   source env/bin/activate
   ```

2. Select the model cache.

   ```sh
   export HF_HOME="$PWD/hf"
   ```

3. Score the saved PLACES regression checkpoint.

   ```sh
   python -m geofm.bench_tobler --task continuous --variant ranges \
     --checkpoints results/tobler-ranges-s0/checkpoints --out /tmp/range-eval \
     results/arcpy_cases/places_continuous_s0.csv
   ```

4. Read the pooled score.

   ```sh
   python -c 'import json; print(json.load(open("/tmp/range-eval/ranges/places_continuous_s0.json"))["score"])'
   ```

The saved PLACES result rounds to **2.04962 MAE**. The adjacent CSV contains the row ID, fold, prediction, and residual. For the classification example, use `--task binary` and `results/arcpy_cases/clearwater_binary_s0.csv`. Its saved score rounds to **0.57893 log loss**.

### Train a new checkpoint

Run this command for a new regression fit. It writes a separate checkpoint under `/tmp`. For classification, use `--task binary` and the filename `binary-ranges.pt`.

```sh
python -m geofm.tobler --task continuous --variant ranges --steps 128 \
  --out /tmp/range-training/continuous-ranges.pt
```

The checkpoint contains the seven learned parameters, the base checkpoint name, the selected update, and the validation loss. Use `--checkpoints /tmp/range-training` to evaluate the new fit.

### Reproduce the ArcPy diagnostic

The example uses a Windows working directory with the original case CSV. The `staged` directory contains the model predictions and matching GWR predictions. Use an ArcGIS Pro Python environment with an active ArcPy license.

1. Copy the range-only prediction CSV to `staged/ranges/places_continuous_s0.csv`.
2. Copy its score JSON to `staged/ranges/places_continuous_s0.json`.
3. Copy `results/arcpy/gwr_places_continuous/predictions.csv` to `staged/gwr/places_continuous_s0.csv`.
4. Run the ArcPy diagnostic.

   ```text
   python arcpy/tobler_moran.py places_continuous_s0.csv staged places-moran.json ranges gwr
   ```

5. Compare the two index values in the output JSON with the PLACES row above.

The runner checks the model case digest and joins each prediction by row ID and fold. It writes the ArcGIS Pro version, neighbor count, Moran’s I, z-score, and p-value. [ArcPy diagnostic implementation](../../arcpy/tobler_moran.py)

## Limits of this comparison

One division of each map supplied all five folds. The pilot did not repeat the comparison with other fold seeds. The seven ranges can change how a head weights distance. They cannot identify the causal effect of one location on another. The selected ranges improved two of six real-data scores over the base model. MGWR, LoRA, and training from scratch remain untested in this comparison.
