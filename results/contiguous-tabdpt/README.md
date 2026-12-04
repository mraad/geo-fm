# Contiguous geographic holdouts

Split each original external case into southern, middle and northern thirds at its two empirical northing tertiles. Keep tied coordinates together. Use only coordinates to assign regions. Each test holds out a single contiguous band containing about one third of the observations. These bands describe the projected study footprint and are not administrative boundaries. Meuse previously used five northing bands. The other three previous tests assigned small grid cells to five folds.

Keep the original observations, predictors, frozen checkpoint, binary probability blend and GWR settings. Score every observation once. Report mean absolute error for regression and log loss for classification. Define the worst candidate region by its highest error. Separately identify the region with the largest candidate error minus GWR error. Positive differences favor GWR. [Case hashes and boundaries](manifest.json)

<img src="regions.png" width="720" alt="Four point maps showing the southern, middle and northern test regions in Ecuador, Meuse, Chicago and California. Each panel has its own map scale.">

## Results

The fixed candidate beat ArcPy GWR on 4 of four pooled datasets and 11 of twelve regions. Each dataset originally had lower pooled error than GWR in the five-fold test.

| Case | Original candidate | Contiguous candidate | Contiguous GWR | Regions won / 3 |
| --- | ---: | ---: | ---: | ---: |
| california_continuous | 53,188.88524 | 64,758.84539 | 80,703.13871 | 2 |
| chicago_binary | 0.59971 | 0.60385 | 0.61565 | 3 |
| ecuador_binary | 0.64048 | 0.63228 | 0.87378 | 3 |
| meuse_continuous | 160.85363 | 186.91171 | 229.57280 | 3 |

## Worst regional errors

| Case | Region with highest candidate error | Candidate error | GWR in that region | Region with largest difference | Candidate minus GWR there |
| --- | --- | ---: | ---: | --- | ---: |
| california_continuous | North | 73,605.89017 | 95,898.31698 | South | +690.31299 |
| chicago_binary | South | 0.65118 | 0.65628 | South | -0.00510 |
| ecuador_binary | North | 0.67376 | 1.01883 | Middle | -0.05577 |
| meuse_continuous | Middle | 232.35892 | 265.78747 | Middle | -33.42855 |

California MAE is in dollars and Meuse MAE is in mg/kg. Chicago and Ecuador use binary log loss. Comparisons with the original split reflect both larger test regions and fewer training rows. These are geographic stress tests on the same observations.

For sites outside the ArcPy prediction extent, the existing benchmark applies the nearest local coefficients fitted by ArcPy. The fold scores record the number of such predictions. The plain foundation model and the local-only classifier are included as controls. [Scores for every region](scored/scores.csv) · [Pooled results and fallback counts](summary.csv) · [ArcPy logs](arcpy/)

## Reproduction

Run `make_cases.py` in this directory. Point the external benchmark’s `run_arcpy.py --root` at this directory in ArcGIS Pro Python. Use `python -m geofm.bench_tabdpt TASK OUTPUT CASE.csv` for each case with the original GPU host environment and the same cached weights. Put its outputs in `model/`. Run `PYTHONPATH=. .venv/bin/python results/contiguous-tabdpt/summarize.py` from the repository root.

## Distance to the nearest training observation

| Case | Original median (km) | Contiguous median (km) | ArcPy fallback sites |
| --- | ---: | ---: | ---: |
| california_continuous | 27.775 | 39.745 | 1862 |
| chicago_binary | 1.766 | 2.995 | 3656 |
| ecuador_binary | 0.269 | 0.444 | 327 |
| meuse_continuous | 0.297 | 0.508 | 67 |
