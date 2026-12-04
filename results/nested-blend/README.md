# Learn the binary blend weight on spatial training folds

## Decision

**Keep 90% local logistic probability as the default for binary prediction.** Learning a weight for each held-out region reduced pooled log loss by 0.00104 on Ecuador. It increased pooled log loss by 0.00256 on Chicago. The learned blend beat the fixed blend in three of six regions. Both blends beat ArcPy GWR in all six regions.

| Dataset | Held-out rows | ArcPy GWR | TabDPT alone | Local logistic alone | Fixed blend | Learned blend |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ecuador landslides | 751 | 0.87378 | 0.81875 | 0.64714 | 0.63228 | **0.63124** |
| Chicago food inspections | 9,226 | 0.61565 | 0.60657 | 0.60494 | **0.60385** | 0.60641 |

Each value is binary log loss. Lower values indicate better probability predictions. Each pooled score gives equal weight to every held-out observation in the dataset. The pooled learned score combines predictions made with three separately selected weights. [Full-precision scores](scores.csv)

## Prediction rule

The target is a sampled landslide in Ecuador or a failed canvass inspection in Chicago. Both models produce a probability for class 1. For a local weight $w$, calculate the final probability as

$$p = (1-w)\,p_{\mathrm{TabDPT}} + w\,p_{\mathrm{local}}.$$

A weight of 0 uses TabDPT alone. A weight of 1 uses the spatial logistic model alone. The fixed comparator uses 0.90. Item 2 learns only this one scalar per outer region. The shared TabDPT v1.3 checkpoint stays frozen.

The local logistic fit uses projected distance. It gives nearby training observations more weight. The Gaussian kernel radius is the distance to the greater of the 32nd neighbor or the neighbor at one quarter of the training count, capped at the training count. The original implementation rounds the quarter count down. The ridge penalty is 0.1. Each fit estimates predictor means and scales from its own training rows. The same component settings apply during weight selection and outer evaluation. [Local logistic implementation](../../geofm/bench_spatial_logit.py) · [TabDPT inference](../../geofm/bench_tabdpt.py)

## Geographic separation

Use the south, middle and north bands from item 1. Their boundaries depend on projected northing. The outer test region contains about one third of the case. Its observations stay outside every fit used to select its weight.

<img src="nested-split.png" width="660" alt="Example with South reserved for testing. The first inner fit trains on Middle and validates on North. The second reverses those roles. The outer evaluation trains on Middle and North and scores South.">

The figure shows the southern test. Rotate the roles for the other two tests. In each of the first two rows, “Test” marks the reserved region. The score for that region is calculated only in the last row. [Region boundaries and maps](../contiguous-tabdpt/README.md)

## Weight selection

1. Reserve one outer region for testing.
2. Fit each component on the first remaining region.
3. Predict probabilities for the second remaining region.
4. Reverse the two inner region roles.
5. Combine the two sets of inner validation predictions.
6. Calculate mean log loss at each of 101 weights from 0.00 through 1.00 in increments of 0.01.
7. Select the weight with the lowest inner log loss.
8. Apply that weight to the two outer component predictions from item 1.
9. Score the resulting probabilities against the observed outer targets.

The two outer component predictions use both outer training regions. Reusing them holds their inputs and fits constant across the fixed and learned blends. For exact ties in inner loss, select the weight closest to 0.90. For an equal distance from 0.90, select the smaller weight. The scoring function clips probabilities to the interval from $10^{-12}$ to $1-10^{-12}$ before taking logarithms. ArcPy predictions enter only at evaluation. [Inner-fold implementation](../../geofm/bench_nested_blend.py) · [Scoring and checks](summarize.py)

## Inner validation

<img src="validation.png" width="720" alt="Inner log loss versus local weight for each reserved region. Dots show the selected weights. The dotted vertical line shows the fixed 90% weight.">

Each curve uses the two training regions available for the named outer test. Read each panel on its own vertical scale. Ecuador selected weights between 80% and 88%. Chicago selected weights between 36% and 88%. The Chicago choices depended more strongly on which regions were available for training. [Validation rows and all 606 loss values](inner/)

## Outer test results

| Dataset | Held-out region | Rows | Selected local weight | ArcPy GWR | Fixed blend | Learned blend | Learned minus fixed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ecuador | South | 251 | 80% | 0.95843 | 0.63277 | 0.63051 | −0.00226 |
| Ecuador | Middle | 252 | 88% | 0.64673 | 0.59096 | 0.59361 | +0.00265 |
| Ecuador | North | 248 | 88% | 1.01883 | 0.67376 | 0.67022 | −0.00355 |
| Chicago | South | 3,076 | 88% | 0.65628 | 0.65118 | 0.65045 | −0.00073 |
| Chicago | Middle | 3,075 | 36% | 0.61187 | 0.59567 | 0.59964 | +0.00397 |
| Chicago | North | 3,075 | 47% | 0.57880 | 0.56467 | 0.56912 | +0.00445 |

<img src="outer-loss.png" width="720" alt="Change in outer log loss relative to the fixed blend. Ecuador improves in South and North. Chicago improves in South and loses ground in Middle and North.">

A negative difference favors learning the weight. Chicago North has the largest increase. Its inner validation selected 47% local weight. On that outer region, the local model alone scored 0.56385 and TabDPT alone scored 0.57556. Giving more weight to TabDPT increased the blend loss. [Chicago row predictions](chicago_binary_s0.csv) · [Ecuador row predictions](ecuador_binary_s0.csv)

## Interpretation and limits

The comparison tests transfer to a new region within each of two datasets. Each inner fit has one region of training observations. Each outer fit has two. The larger outer training set can change both component predictions. A weight that gives the lowest inner loss can therefore perform worse on the outer region. The experiment did not isolate the cause of the weight variation.

All outer tests use the geographic partition already reported in item 1. The nested procedure excludes each outer region during weight selection, but these datasets are familiar benchmarks. The six regional comparisons provide limited evidence for changing the default. Regression uses the frozen TabDPT numeric prediction directly and has no binary blend weight.

## Reproduction and evidence checks

Run the inner jobs from the GPU host project root. Use the existing `nc-env`, cached TabDPT 1.3 safetensors and installed TabDPT 1.3.2 package described in the [shared-checkpoint report](../tabicl-spatial-logit/README.md). The launcher assigns one GPU to each dataset and outer region. It uses six GPUs. Each job performs two inner fits per component. Use a fresh run directory when preserving an existing run.

1. Stage the original [contiguous case CSVs](../contiguous-tabdpt/cases/) on GPU host.
2. Stage the [inner-fold module](../../geofm/bench_nested_blend.py) in the remote project.
3. Launch the six jobs with the [GPU host script](gpu.sh).

   ```sh
   tmux new-session -d -s geofm-nested-blend -c "$PWD" 'bash results/nested-blend/gpu.sh'
   ```

4. Check the supervisor exit code in `nested-blend-run/status` after the session ends.
5. Copy `nested-blend-run/inner/` to `results/nested-blend/inner/`.
6. Rebuild the paired scores from the local repository root.

   ```sh
   PYTHONPATH=. .venv/bin/python results/nested-blend/summarize.py
   ```

7. Rebuild the figures with Matplotlib and pandas.

   ```sh
   uv run --with matplotlib --with pandas python results/nested-blend/figures.py
   ```

For each outer region, the scoring script verifies that the saved inner rows exactly cover the two eligible regions. It checks the case hash against both original outer model runs. It reproduces the selected weight and all 101 inner losses from exported probabilities. It verifies the fixed blend formula and matches each saved GWR probability to the ArcPy output by row and fold. The inner JSON files retain the selected weight, outer region ID, row count, case hash and complete loss curve.
