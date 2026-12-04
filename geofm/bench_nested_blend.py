"""Select one binary blend weight using two inner spatial folds."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from geofm.bench_spatial_logit import local_probability
from geofm.bench_tabdpt import predict
from geofm.bench_tobler import score


def select_weight(rows):
  losses = []
  for percent in range(101):
    w = percent / 100
    pred = (1 - w) * rows.foundation + w * rows.spatial
    losses.append(score(True, rows.target, pred))
  best = min(range(101), key=lambda i: (losses[i], abs(i - 90)))
  return best / 100, losses


def train(case, outer, dest):
  from tabdpt import TabDPTClassifier
  data = pd.read_csv(case)
  assert data.row.is_unique and set(data.task) == {"binary"} and set(data.fold) == {0, 1, 2}
  frame = data[data.fold != outer].reset_index(drop=True)
  columns = frame.filter(regex=r"^X\d+$").columns.tolist()
  inner = frame[["row","fold","target"]].copy()
  model = TabDPTClassifier(compile=False, verbose=False)
  model.binary = True
  for fold in sorted(frame.fold.unique()):
    ref = np.flatnonzero(frame.fold != fold)
    val = np.flatnonzero(frame.fold == fold)
    inner.loc[val, "foundation"] = predict(model,frame[["x","y"]].to_numpy()*1000,
                                            frame[columns].to_numpy(),frame.target.to_numpy(),ref,val).astype(float)
    inner.loc[val, "spatial"] = local_probability(frame.iloc[ref],frame.iloc[val],columns)
  assert len(inner) == len(frame) and not set(inner.row).intersection(data.loc[data.fold == outer,"row"])
  weight, losses = select_weight(inner)
  dest.mkdir(parents=True,exist_ok=True)
  stem = f"{case.stem}-outer{outer}"
  inner.to_csv(dest/(stem+".csv"),index=False)
  (dest/(stem+".json")).write_text(json.dumps(dict(case_sha256=hashlib.sha256(case.read_bytes()).hexdigest(),
      outer=outer, n_inner=len(inner), weight=weight, log_loss_by_percent=losses),indent=2)+"\n")
  print(case.stem,outer,weight,flush=True)


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("case",type=Path)
  parser.add_argument("outer",type=int,choices=range(3))
  parser.add_argument("dest",type=Path)
  args = parser.parse_args()
  train(args.case,args.outer,args.dest)
