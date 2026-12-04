# Repository Guidelines

## Project overview

This repository evaluates geographically weighted foundation models for spatial regression, classification, and Emerging Hot Spot Analysis (EHSA). ArcPy outputs are the reference for ArcGIS comparisons. Read `docs/introduction.md` for a plain-language overview and `docs/overview.md` for technical context.

## Project structure

- `geofm/` contains models, data loaders, spatial folds, forecasting, and benchmark entry points. Key modules include `gwfm.py`, `ehsa.py`, `forecast_ehsa.py`, `data.py`, and `compare.py`.
- `arcpy/` contains ArcGIS Pro runners. `tests/` contains standard-library `unittest` tests.
- `scripts/` contains data preparation and embedding tools. `results/` stores benchmark inputs, predictions, reference outputs, metrics, logs, and reports. `docs/` contains project documentation and figures.
- `docs/datasets.md` describes dataset sources and licenses. `docs/fidelity.md` records ArcPy matching rules.

## Development commands

Run commands from the repository root with the project virtual environment.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e "../tabfm[pytorch]" -e "../timesfm[torch,xreg]" numpy scipy scikit-learn pandas
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m geofm.bench --out results/<run>
.venv/bin/python -m geofm.bench_real --group baselines --out results/<run>
.venv/bin/python -m geofm.compare
```

The first command runs the local test suite without downloading model weights. Benchmark commands may download weights or data. Use a new output directory to preserve earlier results. See `README.md` for EHSA, model-specific, and real-data examples.

## Coding and testing

Follow the style of nearby code. Use two spaces for Python indentation, `snake_case` for functions and modules, and `PascalCase` for classes. Pyright uses the local `.venv` configuration.

Name tests `test_*.py` and test methods `test_*`. Use `unittest`. Run the full suite after code changes. For EHSA changes, run `test_ehsa.py`; for ArcPy parity changes, run `test_ehsa_arcpy.py` and compare new cases against ArcPy outputs.

## Model and benchmark rules

- Compare methods on the same rows, folds, and seeds. Join predictions by row and fold before scoring. Report ArcPy GWR as the reference and identify cases where a different method wins or loses.
- `geofm/gwfm.py` fits local TabFM models on nearby rows. Bisquare weights enter as row repetitions. Local coefficients use central differences and follow ArcPy GWR field names.
- TabFM's PyTorch path needs float32 targets on MPS. `GWRegressor.fit` casts targets before calling it. Keep this cast if you change the model path.
- Tabular benchmarks support `--model {tabfm,tabicl,mitra,mitra_ft}`. EHSA forecasting supports `--forecaster {timesfm3,timesfm25,chronos2}`. Real-data runs support `--emb {satclip,pdfm_lite,lagx}` and `--rate` for count targets with exposure. See `README.md` and each benchmark's `--help` for current options.
- `geofm/ehsa.py` matches saved ArcPy EHSA cases. Its strict 90% rules and trend threshold are documented in `docs/fidelity.md`. Change these rules only when a new ArcPy case supports the change.
- ArcPy GWR prediction at new points is not a local refit. Explain this when comparing it with `gwr-cuda` local predictions.
- Treat `results/arcpy/` as machine-generated reference data. Do not edit existing outputs. Add a new case when the reference changes.
- TabFM pretrained weights are non-commercial and research-only. Check each model's license before sharing results or using its weights.


## Commits and pull requests

Use a short commit subject that names the tool, dataset, or document and states the change. Stage only files for the task. Pull requests should describe the behavior or result, list checks run, and link benchmark reports with datasets, model versions, and seeds.
