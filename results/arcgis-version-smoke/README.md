# ArcPy version smoke test

The two ArcGIS Pro installations gave the same benchmark conclusions on the cases tested. The continuous GWR predictions matched exactly. The binary GWR predictions differed at floating-point roundoff scale. All 12 residual fields gave identical Moran’s I, z-score, and p-value at ArcPy’s returned precision.

| Test | Cases or rows | 3.7.3 result | 3.8.1 result | Largest absolute difference |
| --- | ---: | ---: | ---: | ---: |
| Clearwater GWR log loss | 239 rows | 0.593479 | 0.593479 | 5.11 × 10⁻¹⁵ in a predicted probability |
| Synthetic GWR MAE | 625 rows | 0.784014 | 0.784014 | 0 in a predicted value |
| Global Moran’s I, z-score, and p-value | 12 residual fields | 36 statistics | 36 statistics | 0 at reported precision |

Both versions selected the same neighbor counts in fold order. Clearwater used 158, 172, 192, 189, and 191 neighbors. The grid used 47 neighbors in every fold. Neither run required nearest-model fallback. The results cover these seed-zero GWR fits and residual diagnostics. They do not test MGWR, alternate tool settings, or other ArcGIS tools. [3.7.3 fit outputs](3.7.3/) · [3.8.1 fit and residual outputs](3.8.1/)

## Environments

| Machine | ArcGIS Pro | Build | ArcPy license |
| --- | --- | ---: | --- |
| win-workstation | 3.7.3 | 1901 | Advanced |
| WinVM on Parallels | 3.8.1 | 4371 | Advanced |

The name WinVM identifies the virtual machine. The installed ArcGIS Pro version is 3.8.1. Use the current Windows user when calling ArcPy through Parallels. The command below checks the VM state.

```sh
prlctl status WinVM
```

## Prediction test

Both hosts ran the same [ArcPy GWR runner](../../arcpy/run_gwr.py) against the same seed-zero case CSVs. Clearwater contains 239 binary outcomes. The synthetic continuous grid contains 625 numeric outcomes. Each host fit all five spatial folds separately. The runner used adaptive bisquare weights and golden-search neighborhood selection.

Predictions were matched one-to-one by row ID and fold. The comparison uses the class 1 probability for Clearwater and the predicted value for the grid. Log loss uses probabilities clipped to the interval from 1e-12 to 1 − 1e-12. Mean absolute error uses the original target units. [Paired scores and prediction differences](gwr-comparison.csv)

## Residual test

The Parallels VM ran the [ArcPy Moran runner](../../arcpy/tobler_moran.py) for all six real Kumo benchmark cases. This test held the Kumo and GWR predictions fixed. Each version generated its own row-standardized eight-nearest-neighbor weights on the same point coordinates. Each version then computed Global Moran’s I on the same residuals. The comparison uses the previously saved 3.7.3 outputs from win-workstation for all twelve residual fields. Case SHA-256 digests match across versions. The CSV reports the index, z-score, and p-value returned by ArcPy. Each difference is the 3.8.1 value minus the 3.7.3 value. [Paired spatial statistics](moran-comparison.csv) · [3.7.3 reference statistics](../kumo-s0/moran/)

## Reproduce a case

Run these commands with the ArcGIS Pro Python interpreter on each Windows host. Use a fresh local output directory for each GWR fit. For the residual test, the staged prediction directory contains the original Kumo predictions and score JSON under `kumo/`. The staged GWR CSV under `gwr/` has the same filename as the case CSV.

1. Fit the Clearwater folds.

   ```text
   python run_gwr.py cases/clearwater_binary_s0.csv fit-clearwater
   ```

2. Compute the two Clearwater residual statistics.

   ```text
   python tobler_moran.py cases/clearwater_binary_s0.csv . clearwater-moran.json kumo gwr
   ```
