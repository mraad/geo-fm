# arcpy.stats.GWR (BINARY, GOLDEN_SEARCH) kills Python in ArcGIS Pro 3.8.1: "_PyThreadState_Attach: non-NULL old thread state"

## Summary

`arcpy.stats.GWR` with `model_type="BINARY"`, `neighborhood_type="NUMBER_OF_NEIGHBORS"` and
`neighborhood_selection_method="GOLDEN_SEARCH"` terminates the Python process with a fatal error on the
attached data. No geoprocessing error is raised, so a script cannot catch it.

With the same data and settings:

- the same tool with `USER_DEFINED` neighbors returns `ERROR 110242` normally;
- the golden search from other minimums returns `ERROR 110242` normally.

The crash appears to be the error path of the golden search. The condition that gives `ERROR 110242`
elsewhere instead ends the process.

**This is a regression from ArcGIS Pro 3.7.3.** With the same data and the same script, 3.7.3 fits all three
models (see "Runs"). With 240 fixed neighbors, 3.7.3 gives `WARNING 110259` and a model, where 3.8.1 gives
`ERROR 110242`. So 3.8.1 also seems to treat a condition as an error that 3.7.3 treated as a warning.

## Environment

- ArcGIS Pro 3.8.1, Python 3.13.18 (the `arcgispro-py3` environment), Windows 11 build 26200 (VM, 8 cores), Advanced license.
- ArcGIS Pro 3.7.3, Python 3.13.13, Windows (separate machine, 12 cores): no crash, same script and data.

## Steps to reproduce

1. Copy this folder to a local disk.
2. Open the ArcGIS Pro Python Command Prompt in the folder.
3. Run `python repro.py golden`.

The script makes a point feature class from `gwr_crash_data.csv` in `repro.gdb` and calls:

```python
arcpy.stats.GWR(in_features=fc, dependent_variable="TARGET", model_type="BINARY",
                explanatory_variables=["X1", ..., "X31"], output_features=...,
                neighborhood_type="NUMBER_OF_NEIGHBORS", local_weighting_scheme="BISQUARE",
                neighborhood_selection_method="GOLDEN_SEARCH", minimum_number_of_neighbors=240)
```

## Data

`gwr_crash_data.csv` has 2,508 points:

- `x`, `y`: coordinates in km. The script places them in WGS 1984 UTM Zone 33N (EPSG:32633).
- `X1`..`X31`: numeric explanatory variables.
- `target`: 0/1, about 85% ones.

The rows are United States counties, built from public data (county election results, CDC PLACES, and
Census and USDA county tables). Columns are numbered; their meaning does not matter for the crash.

## Expected

A fitted model, as ArcGIS Pro 3.7.3 gives. If 3.8.1 refuses the data on purpose: `ERROR 110242` ("There is
not enough variation in the Dependent Variable for at least one local neighborhood"), raised as
`arcgisscripting.ExecuteError`, not a fatal Python error.

## Actual

```
3.8.1 3.13.18 golden 240 2508 points 31 variables
Fatal Python error: _PyThreadState_Attach: non-NULL old thread state
Python runtime state: initialized

Current thread 0x0000205c (most recent call first):
  File "C:\Program Files\ArcGIS\Pro\Resources\ArcToolbox\Scripts\GWR.py", line 3004 in __optimizeKNN
  File "C:\Program Files\ArcGIS\Pro\Resources\ArcToolbox\Scripts\GWR.py", line 2942 in __init__
  <invalid frame>

Extension modules: numpy._core._multiarray_umath, ... (total: 156)
```

The process exits with code 3221227010 (0xC000013A). `GWR.py` line 3004 is `success = self.gwr.calculate()`,
where `self.gwr` is `ARC._ss.OptimizedGGWR(...)`.

## Runs (all with the attached data and `repro.py`)

| Command | Selection | ArcGIS Pro 3.8.1 | ArcGIS Pro 3.7.3 |
|---|---|---|---|
| `python repro.py golden` | GOLDEN_SEARCH, minimum 240 | **fatal Python error** | fit: 918 neighbors, AICc 954.6564 (`WARNING 110306`) |
| `python repro.py golden 120` | GOLDEN_SEARCH, minimum 120 | **fatal Python error** | not run |
| `python repro.py golden 480` | GOLDEN_SEARCH, minimum 480 | `ERROR 110242` | fit: 929 neighbors, AICc 954.3866 (`WARNING 110306`) |
| `python repro.py manual` | USER_DEFINED, 240 neighbors | `ERROR 110242` | fit: 240 neighbors, AICc 2313.8087, `WARNING 110259` |
| default minimum (30), then 60 | GOLDEN_SEARCH | `ERROR 110242` | not run with this data |

`WARNING 110259`: "At least one local regression had very limited variation after applying the weights. Use
caution when interpreting the results." `WARNING 110306`: the final model did not have the lowest AICc found
in the golden search.

The crash is the same in a new process and after earlier failed calls in the same process. Forest-based
Classification and Regression and GWR with 5 explanatory variables (same points, same target) run without
problems.

## Probable cause (not confirmed)

`_PyThreadState_Attach: non-NULL old thread state` is a check that Python 3.13 added. It fails when native
code attaches a thread state to a thread that already has one: for example, a worker thread that calls the
Python C API (to add a message or raise an error) without releasing or acquiring the GIL in the right order.
Each 3.8.1 call above meets the same 110242 condition, but only the golden search crashes, and only from
some minimums. Both releases ship Python 3.13, so the Python version alone does not explain the change.

Our guess: in 3.8.1, a local fit with very limited variation (`WARNING 110259` in 3.7.3) now raises
`ERROR 110242`. `OptimizedGGWR.calculate()` evaluates candidate bandwidths on worker threads. When the new
error is raised from a worker thread, the thread state is wrong and Python stops. From minimum 480 the error
appears to be raised before the parallel part, so it reaches Python normally.

Questions for the GWR team:
1. Is the change from `WARNING 110259` (3.7.3) to `ERROR 110242` (3.8.1) for this data intended?
2. If it is, can the golden search raise `ERROR 110242` without the fatal error?

## Other versions

ArcGIS Pro 3.7.3 does not crash with `repro.py` (table above). In our pipeline it also fitted the same model on
two other splits of the same counties (10 folds): `ERROR 110242` at minimums 30 and 60 (and 120 on most
folds), then a fit from 240.

## Files

- `README.md`: this report.
- `repro.py`: the reproduction script (arcpy only).
- `gwr_crash_data.csv`: the input data.
