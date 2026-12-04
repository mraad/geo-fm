# Can one prediction rule beat ArcPy GWR on every case?

**Use TabDPT v1.3 when the requirement is one pretrained checkpoint for both tasks.** The checkpoint alone beat ArcPy GWR in 37 of 40 pooled comparisons. Its three losses were on the synthetic binary grid. Even on that grid, its five-seed mean log loss was marginally lower than GWR's (0.35567 versus 0.35591).

Adding the fixed spatial logistic component raised the shared-checkpoint result to **40 of 40 pooled comparisons and 180 of 200 individual folds**. The regressions use only the foundation model. The binary probability is 10% TabDPT and 90% local logistic. These are results for eight cases and five seeds. The spatial component improved grid performance and reduced the advantage that pure TabDPT had on the two real binary cases. Use the unchanged hybrid as the candidate for external confirmation. Include plain TabDPT and local logistic as separate controls.

| Shared-checkpoint pipeline | Pooled scores better than GWR | What runs at prediction time |
| --- | ---: | --- |
| TabDPT alone | 37 / 40 | Single frozen checkpoint with native classification and regression heads |
| TabDPT plus spatial logistic | 40 / 40 | Same checkpoint for both tasks, with distance-weighted logistic probabilities added for binary outcomes |

GPU host ran the same safetensors file for both tasks with package `tabdpt==1.3.2`, weights `tabdpt1_3.safetensors`, Hugging Face revision `a5ca6e01c0fa09ec68c73e958e5199d1932abb3a`. Each of eight GPUs handled one case. Inference used the native full-context path, a single estimator, seed 0, and compilation disabled. No network tuning or checkpoint updates were needed. The binary blending rule was fixed in the TabICLv2 experiment before evaluating TabDPT. For the shared-checkpoint run, first use `python -m geofm.bench_tabdpt TASK OUTPUT CASES...`. Then pass that output as `--base` in the scoring command below. [Model card](https://huggingface.co/Layer6/TabDPT) · [Implementation](../../geofm/bench_tabdpt.py) · [Seed 0](shared0/scores.csv) · [Seed 1](shared1/scores.csv) · [Seed 2](shared2/scores.csv) · [Seed 3](shared3/scores.csv) · [Seed 4](shared4/scores.csv)

## Comparison with task-specific checkpoints

**Yes for the eight pooled case scores in this benchmark.** A hybrid using frozen TabICLv2 for regression and a spatial logistic component for binary classification beat the saved ArcPy GWR reference on all 40 dataset–seed comparisons. It won 181 of 200 individual folds. Its narrowest pooled victory was the seed-zero synthetic binary grid. GWR scored 0.37125 log loss and the hybrid scored 0.37004.

## TabICLv2 development experiment

### What the model computes

For continuous outcomes, use the existing frozen, full-context TabICLv2 regression prediction. For binary outcomes, compute `0.10 × TabICLv2 probability + 0.90 × local logistic probability`. Apply the same rule to every location and dataset. The binary and regression TabICLv2 checkpoints are task-specific. The binary component fits local supervised coefficients at prediction time. ArcPy supplies the reference scores only.

Fit the logistic component separately at each query using the outer fold's training rows. Standardize the original predictors using training statistics. Give each training observation a Gaussian weight `exp(−0.5 × (distance / radius)²)`. Choose the radius as the distance to the kth training point, where k is the larger of 32 or one quarter of the training rows, capped at the training count. Use a ridge penalty of 0.1 on all coefficients, including the intercept. Nearby observations have more influence, and a sparse area gets a wider radius. Score class-1 probabilities with log loss and numeric predictions with mean absolute error. Both metrics favor smaller values.

## Evidence across five seeds

Each cell below averages five pooled seed scores. The final column counts individual folds with strictly lower error than ArcPy GWR. The same real observations recur across seeds. The synthetic seeds also change the generated samples. These repeats measure sensitivity within the existing benchmark.

| Case | ArcPy GWR | Foundation alone | Local logistic alone | Hybrid | Folds won / 25 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clearwater | 0.61906 | 0.57682 | 0.59977 | 0.58955 | 24 |
| Election | 1.53262 | 0.24758 | 0.36180 | 0.32200 | 25 |
| Synthetic binary | 0.35591 | 0.35917 | 0.35089 | 0.35084 | 15 |
| PLACES | 2.19884 | 2.04944 | — | 2.04944 | 20 |
| PM2.5 | 12.24558 | 6.69882 | — | 6.69882 | 24 |
| SDOH poverty | 5.11558 | 3.85777 | — | 3.85777 | 25 |
| Seattle housing | 0.07248 | 0.06569 | — | 0.06569 | 23 |
| Synthetic continuous | 0.70675 | 0.52096 | — | 0.52096 | 25 |

The spatial logistic fit alone beat GWR on the synthetic binary grid on all five seeds. Adding the foundation probability improved mean grid log loss by about 0.00005. On both real binary datasets the foundation model alone had the lowest five-seed mean. The experiment supports a hybrid for the stated win criterion. It gives little evidence that a neural checkpoint learned the missing spatial relationship.

## Development and confirmation

Seed zero was visible during development. The frozen foundation model won seven of eight cases. A 50/50 blend with a global logistic model with coordinate–predictor interactions scored 0.37355 on the binary grid. A 50/50 blend with the distance-weighted fit scored 0.37402. Both lost to GWR. The local fit alone scored 0.36953. We therefore tried 90% local weight and applied it unchanged to seeds 1–4. All 32 additional pooled comparisons favored the rule. Different regions and domains remain the stronger test. The [external evaluation](../external-tabdpt/README.md) applies this same rule to four new datasets. [Global interaction experiment](seed0/scores.csv) · [Equal-weight local experiment](local0/scores.csv) · [External test specifications](../../docs/datasets.md#four-external-tests-for-the-gwr-comparison)

## Literature and architecture

- Geographically weighted elastic-net logistic regression provides a precedent for shrinking local coefficients when neighboring predictors are correlated. We used its ridge special case and a fixed bandwidth rule. The paper motivates the component. The benchmark measures this implementation. [Geographically weighted elastic net logistic regression](https://link.springer.com/article/10.1007/s10109-018-0280-7)
- Kriging prior regression combines spatial estimates with a tabular foundation model on six soil datasets. It supports testing a classical spatial component alongside a foundation model. Its evidence concerns continuous soil properties. [Kriging prior regression](https://arxiv.org/abs/2509.09408)
- A review of five historical spatial prediction contests found that many original winners held up and methods diverged most far from observations. Keep identical spatial holdouts and publish losses by region. [Spatial prediction contests](https://arxiv.org/abs/2611.41317)
- TabDPT implements a different interpretation of one foundation model. Both tasks share the pretrained transformer. Separate heads produce probabilities or numbers. This architecture meets the single-backbone requirement directly. [TabDPT paper](https://arxiv.org/abs/2410.18164) · [Released weights](https://huggingface.co/Layer6/TabDPT)

## Reproduction

GPU host evaluated the frozen TabICLv2 checkpoints using eight independent GPU workers, one per case. Each worker ran the existing `geofm.bench_tobler --variant base` entry point for seeds 1–4 with the original shared CSVs. Seed zero reuses the saved base pilot. The local scorer verifies the foundation prediction case digest, joins all methods one-to-one on row and fold, fits each spatial component with the held-out fold excluded, and records full-precision predictions and scores.

```sh
.venv/bin/python -m geofm.bench_spatial_logit --local --spatial-weight 0.9 \
  --base results/tabicl-spatial-logit/base --out /tmp/geofm-seed1 \
  results/arcpy_cases/{clearwater_binary,election_binary,synthetic_binary,places_continuous,pm25_continuous,sdoh_continuous,seattle_continuous,synthetic_continuous}_s1.csv
```

[Seed 0](fixed0/scores.csv) · [Seed 1](fixed1/scores.csv) · [Seed 2](fixed2/scores.csv) · [Seed 3](fixed3/scores.csv) · [Seed 4](fixed4/scores.csv) · [Implementation](../../geofm/bench_spatial_logit.py)
