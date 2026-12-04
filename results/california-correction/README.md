# California housing residual correction

**Keep frozen TabDPT for California house-value prediction.** The fixed correction increased mean absolute error (MAE) on both spatial partitions. It improved one grid fold and none of the three contiguous regions. The experiment used the same 10,000 California census block groups as the original benchmark. The target is median house value in dollars.

## Held-out prediction error

| Partition | ArcPy GWR MAE | Frozen TabDPT MAE | Corrected MAE | Change from frozen |
| --- | ---: | ---: | ---: | ---: |
| Five grid folds | $69,677 | $53,189 | $76,314 | +$23,126 |
| Three contiguous regions | $80,703 | $64,759 | $76,859 | +$12,100 |

Changes use full-precision scores before rounding. On the grid split, the correction erased the foundation model’s advantage over GWR. On the contiguous split, the corrected model still beat GWR, but the frozen model had the lowest pooled error. The two partitions reuse the same observations. [Scores by fold](scores.csv) · [Original grid benchmark](../external-tabdpt/README.md) · [Contiguous-region benchmark](../contiguous-tabdpt/README.md)

<img src="fold-errors.png" width="700" alt="Three bars per held-out fold compare dollar MAE for GWR, frozen TabDPT and corrected TabDPT. Grid fold 2 is the only fold where correction improves on frozen TabDPT.">

## Spatial clustering of held-out errors

ArcGIS Pro 3.8.1 computed Global Moran’s I on the 10,000 pooled held-out residuals in each partition. The three methods used the same coordinates and the same row-standardized eight-nearest-neighbor weights within each partition. A larger positive index indicates stronger clustering of similar errors.

| Partition | ArcPy GWR | Frozen TabDPT | Corrected |
| --- | ---: | ---: | ---: |
| Five grid folds | 0.085509 | 0.553190 | 0.784931 |
| Three contiguous regions | 0.050029 | 0.645723 | 0.766584 |

The correction increased residual clustering on both partitions. GWR retained the lowest residual clustering and frozen TabDPT retained the lowest pooled dollar error. This result applies to this fixed kernel and housing sample. [Grid statistics](external/moran.json) · [Contiguous statistics](contiguous/moran.json)

## How the correction works

For each outer fold, reserve its rows for the final test. Use the remaining geographic folds to estimate errors at training locations. In each inner fit, withhold one whole training fold. Fit the TabDPT context on the other training folds. Predict the withheld training fold. Its residual is observed value minus predicted value. A positive residual means TabDPT underestimated the value. Each training row supplies one cross-fitted residual.

At a held-out location, calculate the projected distance in kilometers to each outer training location. Give a training residual at distance $d$ the weight $a(d)=\exp[-d^2/(2h^2)]$, with $h=25$ km. Add the following adjustment to the frozen outer prediction:

$$\Delta(x)=\frac{\sum_i a(d_i)\,r_i}{1+\sum_i a(d_i)}.$$

The extra 1 in the denominator has the effect of one zero-dollar residual at full weight. The adjustment approaches zero when all training sites are distant. The adjustment can still be large when many training sites have similar errors. The 25 km range and the zero-residual weight were fixed before scoring. The experiment fitted no new checkpoint weights and applied no price clipping. [Cross-fitting and kernel](../../geofm/bench_residual.py)

## What transferred across regions

<img src="adjustments.png" width="660" alt="Two California maps show the dollar adjustment added to each frozen prediction. Red increases the prediction and blue decreases it. Both maps use the same scale.">

The average absolute adjustment was $50,352 for grid folds and $27,641 for contiguous regions. The color scale saturates at ±$100,000. Scoring uses the full adjustment. In grid fold 1, the frozen model overestimated values by $24,479 on average. The correction added another $43,258 on average. In grid fold 2, the frozen model overestimated by $36,346 and the correction subtracted $25,265 on average. Its MAE fell from $56,401 to $46,912. These checks explain why a nearby training error sometimes helped and sometimes amplified the original error.

## Split design and checks

- **Grid folds.** Five outer fits use four remaining folds for cross-fitting. Each of 20 inner fits uses three folds to predict the fourth.
- **Contiguous regions.** Three outer fits use the two remaining regions for cross-fitting. Each of six inner fits uses one region to predict the other. Inner fits therefore have fewer training observations than the outer model.
- **Held-out scores.** The scorer retains the existing outer predictions from frozen TabDPT and ArcPy Pro 3.8.1 GWR. It verifies the case digest for each reference. It matches rows by ID and fold. It checks that the stored residuals match the inner predictions and training targets. It requires a finite corrected prediction for every test row. The correction function receives only reference coordinates, training residuals and query coordinates. [Scoring code](score.py) · [Inner predictions and case hashes](inner/)

## Reproduce the evaluation

1. Stage both original California case files on GPU host.
2. Stage the [cross-fitting module](../../geofm/bench_residual.py) in the GPU host project.
3. Launch the [eight-worker script](gpu.sh) from the GPU host project root.

   ```sh
   tmux new-session -d -s geofm-residual -c "$PWD" 'bash results/california-correction/gpu.sh'
   ```

4. Check the exit code in `california-residual-run/status` after the session ends.
5. Copy the `external/` and `contiguous/` CSV and JSON outputs into `results/california-correction/inner/`.
6. Generate the held-out scores from the repository root.

   ```sh
   PYTHONPATH=. .venv/bin/python results/california-correction/score.py
   ```

7. Run `results/california-correction/run_moran.py` with the licensed ArcGIS Pro Python interpreter.
8. Run `results/california-correction/figures.py` with Matplotlib and pandas.

The run used the cached TabDPT v1.3 checkpoint, package 1.3.2, one estimator and seed zero. Each GPU host GPU processed one outer fold in tmux. The reference and corrected predictions remain paired in the [grid output](external/california_continuous_s0.csv) and [contiguous output](contiguous/california_continuous_s0.csv).
