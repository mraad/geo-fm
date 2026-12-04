"""Run from the repository root after copying both GPU host evaluation directories."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from geofm.bench_tobler import score


root = Path(__file__).resolve().parent
methods = ("gwr", "full", "control", "scales")
scores, bins, distances = [], [], []
files = sorted((root / "evaluation/scales").glob("*.csv"))
assert len(files) == 8
for file in files:
  case = Path("results/arcpy_cases") / file.name
  frame = pd.read_csv(case)
  n = len(frame)
  dataset = file.stem.removesuffix("_s0")
  binary = dataset.endswith("_binary")
  digest = hashlib.sha256(case.read_bytes()).hexdigest()
  frozen = "tabfm10" if binary else "tabfm11"
  contexts = []
  for method in methods:
    if method == "gwr":
      path = Path("results/arcpy") / ("gwr_" + dataset) / "predictions.csv"
      col = "prob_1" if binary else "predicted"
    else:
      path = (Path("results/noncommercial-s0/evaluation") / frozen if method == "full"
              else root / "evaluation" / method) / file.name
      assert json.loads(path.with_suffix(".json").read_text())["case_sha256"] == digest
      col = "prediction"
    pred = pd.read_csv(path)[["row", "fold", col]].rename(columns={col: method})
    frame = frame.merge(pred, on=["row", "fold"], validate="one_to_one")
    assert len(frame) == len(pred) == n
    if method in ("control", "scales"):
      indices = np.load(path.with_name(file.stem + "-context.npz"))["indices"]
      folds = frame.fold.to_numpy()
      assert indices.shape == (n, 64) and indices.min() >= 0 and indices.max() < n
      assert np.all(folds[indices] != folds[:, None])
      assert np.all(np.diff(np.sort(indices, axis=1), axis=1) > 0)
      contexts.append(indices)
    if binary:
      for b, g in frame.groupby(np.minimum((10 * frame[method]).astype(int), 9)):
        bins.append(dict(dataset=dataset, method=method, lower=b/10, upper=(b+1)/10,
                         n=len(g), mean_probability=g[method].mean(), observed_frequency=g.target.mean()))
  assert np.array_equal(*contexts)
  coords = frame[["x", "y"]].to_numpy()
  for fold, g in frame.groupby("fold"):
    frame.loc[g.index, "distance"] = cKDTree(coords[frame.fold != fold]).query(coords[g.index])[0]
  def errors(g):
    return {m: score(binary, g.target.to_numpy(), g[m].to_numpy()) for m in methods}
  for fold, g in [("all", frame), *frame.groupby("fold")]:
    scores.append(dict(dataset=dataset, fold=fold, n=len(g), **errors(g)))
  for interval, g in frame.groupby(pd.qcut(frame.distance, 3, duplicates="drop"), observed=True):
    distances.append(dict(dataset=dataset, min_km=g.distance.min(), max_km=g.distance.max(),
                          n=len(g), **errors(g)))
for name, rows in (("scores", scores), ("calibration", bins), ("distance", distances)):
  pd.DataFrame(rows).to_csv(root / (name + ".csv"), index=False)
print(pd.DataFrame(scores).query("fold == 'all'").round(5).to_string(index=False))
