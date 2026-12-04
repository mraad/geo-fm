# Fidelity of geofm.ehsa against arcpy

Oracle: `arcpy.stpm.CreateSpaceTimeCubeDefinedLocations` + `arcpy.stpm.EmergingHotSpotAnalysis`, ArcGIS Pro 3.8.1 on the Parallels VM `WinVM`, run by `arcpy/run_ehsa.py`. Fixed distance 1.5 grid units (1500 m in UTM 33N), neighborhood time step 1, global window `ENTIRE_CUBE`. Saved outputs: `results/arcpy/ehsa_synthetic/` (144 locations x 20 steps, `data.hotspot_cube()`) and `results/arcpy/ehsa_edge/` (384 x 20, cases made to hit exactly 90 %). `tests/test_ehsa_arcpy.py` replays both.

| Item | Result |
| --- | --- |
| Gi* z per bin | equal (max abs diff 0.0). Binary weights; mean and sd over all bins; temporal neighbors are the same step and `time_step` steps before. |
| HS_BIN per bin | equal. Benjamini-Hochberg FDR run separately at 90, 95 and 99 % gives levels 1, 2, 3, signed by z. |
| Hot / cold state | a bin is hot or cold at 90 % or more (any non-zero HS_BIN). |
| Mann-Kendall z per location | equal (max abs diff 0.0). Series is the location's Gi* z; tie-corrected variance; continuity correction. |
| Trend significance | p < 0.10, no FDR (arcpy TREND_BIN is non-zero for p < 0.10). |
| Categories | equal at all 528 locations. |

Rules that the Esri help page leaves open, and what arcpy does:

- The 90 % threshold is strict: a location hot in exactly 18 of 20 steps is not Intensifying / Persistent / Diminishing / Historical. With the final step hot it falls to Consecutive or Sporadic; with the final step not hot it is No Pattern Detected.
- The first time step has fewer temporal neighbors, so its |Gi*| is smaller. A flat, strong hot or cold block can then show a significant Mann-Kendall trend (for example, Intensifying Cold Spot). arcpy does the same.

Not checked yet: `K_NEAREST_NEIGHBORS` and contiguity conceptualizations, `NEIGHBORHOOD_TIME_STEP` / `INDIVIDUAL_TIME_STEP` global windows, polygon cubes, and empty bins.

## GWR prediction at new locations (arcpy 3.8.1, `arcpy/run_gwr.py`)

Case: synthetic GWR grid, seed 0, fold 3 (CONTINUOUS, adaptive bisquare, golden search on AICc).

| Item | Result |
| --- | --- |
| Neighbors per fold | equal to gwr-cuda (47 in all 5 folds) |
| Coefficients at training features | equal to a local weighted least-squares fit (max abs diff 0.0) |
| Coefficients at prediction locations | **not** a local fit at the new point: no bandwidth reproduces them. They are close to a bisquare-weighted average of the 47 nearest training-feature coefficients (mean abs diff 0.004, max 0.07). Exact rule unknown. |
| Out-of-sample RMSE, seed 0 | arcpy 1.057; gwr-cuda refit at each new point (`bench.gwr_predict`) 0.944 |

So "GWR" in Phase 1 before 2026-12-02 is gwr-cuda's refit at each new point, not arcpy's prediction.
`geofm.compare` reports both rows; arcpy's own prediction is the arcpy baseline.
