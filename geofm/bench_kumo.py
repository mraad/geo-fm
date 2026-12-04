"""Frozen Kumo Large on shared ArcPy case files. Requires structured-data-models==0.3.0."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from geofm.bench_tobler import evaluate


@torch.inference_mode()
def predict_fold(model, xy, X, y, ref, query, query_x=None):
  import sdm

  # Only reference labels enter the model. Keep features numerical even for low-cardinality columns.
  coords = xy[np.r_[ref, query]]
  values = np.vstack((X[ref], X[query] if query_x is None else query_x))
  features = pd.DataFrame(np.column_stack((coords, values)), columns=["x", "y"] + [f"X{i+1}" for i in range(X.shape[1])])
  context = pd.DataFrame({"target": y[ref].astype(int if model.binary else float)})
  if model.binary and set(context.target) != {0, 1}:
    raise ValueError("Binary context must contain both classes")
  x = sdm.TableTensor.from_pandas(df=features, stypes=dict.fromkeys(features, "numerical"), device="cuda")
  labels = sdm.TableTensor.from_pandas(df=context, stypes={"target": "categorical" if model.binary else "numerical"},
                                      device="cuda")
  torch.manual_seed(0)
  with torch.autocast("cuda", dtype=torch.float16):
    out = model(x_context=x[:len(ref)], y_context=labels[:, "target"], x_query=x[len(ref):], num_estimators=1)
  column = "1" if model.binary else "q500"
  result = out.to_pandas()
  result.columns = result.columns.map(str)
  return result[column].to_numpy(dtype=float)


if __name__ == "__main__":
  from sdm.models import KumoTabular
  ap = argparse.ArgumentParser()
  ap.add_argument("--task", choices=("binary", "continuous"), required=True)
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("cases", nargs="+", type=Path)
  args = ap.parse_args()
  binary = args.task == "binary"
  model = KumoTabular(task="classification" if binary else "regression", size="large", device="cuda").eval()
  model.binary = binary
  for case in args.cases:
    evaluate(model, case, args.out, predict_fold=predict_fold)
