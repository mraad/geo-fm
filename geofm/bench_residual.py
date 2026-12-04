"""Construct cross-fitted residuals inside one California outer training set."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from geofm.bench_tabdpt import predict


def correction(ref_xy, residual, query_xy):
  """Add one zero residual of unit weight and smooth in projected kilometers."""
  delta = np.empty(len(query_xy))
  for i in range(0, len(delta), 256):
    d2 = cdist(query_xy[i:i+256], ref_xy, metric="sqeuclidean")
    weights = np.exp(-d2 / (2 * 25**2))
    delta[i:i+256] = (weights @ residual) / (1 + weights.sum(axis=1))
  return delta


def crossfit(case, outer, out):
  from tabdpt import TabDPTRegressor
  data = pd.read_csv(case)
  assert data.row.is_unique and set(data.task) == {"continuous"} and outer in set(data.fold)
  train = data[data.fold != outer].reset_index(drop=True)
  assert train.fold.nunique() >= 2 and train.groupby(["x","y"]).fold.nunique().max() == 1
  xy = train[["x","y"]].to_numpy()*1000
  X = train.filter(regex=r"^X\d+$").to_numpy()
  y = train.target.to_numpy()
  model = TabDPTRegressor(compile=False, verbose=False)
  model.binary = False
  preds = np.full(len(y),np.nan)
  for inner in sorted(train.fold.unique()):
    fit, val = np.flatnonzero(train.fold != inner), np.flatnonzero(train.fold == inner)
    preds[val] = predict(model,xy,X,y,fit,val)
  assert np.isfinite(preds).all()
  out.mkdir(parents=True,exist_ok=True)
  train[["row","fold"]].assign(inner_prediction=preds,residual=y-preds).to_csv(out/f"outer{outer}.csv",index=False)
  (out/f"outer{outer}.json").write_text(json.dumps(dict(outer=outer,n=len(train),
      case_sha256=hashlib.sha256(case.read_bytes()).hexdigest()),indent=2)+"\n")


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("case",type=Path)
  parser.add_argument("outer",type=int)
  parser.add_argument("out",type=Path)
  args = parser.parse_args()
  crossfit(args.case,args.outer,args.out)
