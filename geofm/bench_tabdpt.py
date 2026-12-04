"""Evaluate a single shared TabDPT checkpoint on ArcPy case files."""
import argparse
from pathlib import Path

import numpy as np

from geofm.bench_tobler import evaluate


def predict(model, xy, X, y, ref, query, query_x=None):
  model.fit(np.column_stack((xy[ref], X[ref])), y[ref])
  features = np.column_stack((xy[query], X[query] if query_x is None else query_x))
  if model.binary:
    assert np.array_equal(np.unique(y[ref]), [0, 1])
    return model.predict_proba(features, seed=0)[:, 1]
  return model.predict(features, n_ensembles=1, seed=0)


if __name__ == "__main__":
  from tabdpt import TabDPTClassifier, TabDPTRegressor
  ap = argparse.ArgumentParser()
  ap.add_argument("task", choices=["binary", "continuous"])
  ap.add_argument("out", type=Path)
  ap.add_argument("cases", type=Path, nargs="+")
  args = ap.parse_args()
  model = (TabDPTClassifier if args.task == "binary" else TabDPTRegressor)(compile=False, verbose=False)
  model.binary = args.task == "binary"
  for case in args.cases:
    evaluate(model, case, args.out, predict_fold=predict)
