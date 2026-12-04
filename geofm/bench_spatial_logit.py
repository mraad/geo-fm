"""Score frozen TabICLv2 with a fixed spatially varying logistic component."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from geofm.bench_tobler import score


def spatial_probability(train, query, columns):
  coords = ["x", "y"]
  location = StandardScaler().fit(train[coords])
  covariates = StandardScaler().fit(train[columns])
  def design(frame):
    xy = location.transform(frame[coords])
    x = covariates.transform(frame[columns])
    return np.column_stack((x, xy, x * xy[:, :1], x * xy[:, 1:]))
  if train.target.nunique() == 1:
    return np.full(len(query), train.target.iloc[0], dtype=float)
  model = LogisticRegression(C=1, max_iter=1000).fit(design(train), train.target)
  return model.predict_proba(design(query))[:, 1]


def local_probability(train, query, columns):
  scaler = StandardScaler().fit(train[columns])
  x = np.column_stack((np.ones(len(train)), scaler.transform(train[columns])))
  q = np.column_stack((np.ones(len(query)), scaler.transform(query[columns])))
  y = train.target.to_numpy()
  k = min(len(train), max(32, len(train) // 4))
  penalty = np.eye(x.shape[1]) * 0.1
  predictions = []
  for start in range(0, len(query), 32):
    rows = slice(start, start + 32)
    distance = cdist(query[["x", "y"]].iloc[rows], train[["x", "y"]])
    radius = np.maximum(np.partition(distance, k - 1)[:, k - 1], 1e-8)
    weight = np.exp(-0.5 * (distance / radius[:, None])**2)
    beta = np.zeros((len(distance), x.shape[1]))
    for _ in range(50):
      prob = expit(beta @ x.T)
      gradient = (weight * (y - prob)) @ x - beta @ penalty
      hessian = (x.T[None] * (weight * prob * (1 - prob))[:, None]) @ x + penalty
      update = np.linalg.solve(hessian, gradient[..., None])[..., 0]
      beta += update / np.maximum(1, np.abs(update).max(axis=1, keepdims=True))
      if np.abs(update).max() < 1e-6:
        break
    else:
      raise RuntimeError("Spatial logistic fit failed to converge")
    predictions.extend(expit((q[rows] * beta).sum(axis=1)))
  return np.asarray(predictions)


def run(case, base, out, local, spatial_weight):
  frame = pd.read_csv(case)
  digest = hashlib.sha256(case.read_bytes()).hexdigest()
  assert json.loads((base / case.with_suffix(".json").name).read_text())["case_sha256"] == digest
  keys = ["row", "fold"]
  n = len(frame)
  fm = pd.read_csv(base / case.name)[keys + ["prediction"]].rename(columns={"prediction":"foundation"})
  binary = frame.task.iloc[0] == "binary"
  name, seed = case.stem.rsplit("_s", 1)
  gwr_dir = "gwr_" + name + ("_s" + seed if seed != "0" else "")
  ref = pd.read_csv(case.parent.parent / "arcpy" / gwr_dir / "predictions.csv")
  col = "prob_1" if binary else "predicted"
  frame = frame.merge(fm, on=keys, validate="one_to_one").merge(
      ref[keys + [col]].rename(columns={col:"gwr"}), on=keys, validate="one_to_one")
  assert len(frame) == n == len(ref) == len(fm)
  assert frame.target.notna().all()
  frame["prediction"] = frame.foundation
  if binary:
    columns = frame.filter(regex=r"^X\d+$").columns.tolist()
    for fold, query in frame.groupby("fold"):
      predict = local_probability if local else spatial_probability
      p = predict(frame.loc[frame.fold != fold], query, columns)
      frame.loc[query.index, "spatial"] = p
    frame["prediction"] = (1 - spatial_weight) * frame.foundation + spatial_weight * frame.spatial
  methods = ["gwr", "foundation", "prediction"] + (["spatial"] if binary else [])
  metrics = []
  for fold, rows in [("all", frame), *frame.groupby("fold")]:
    metrics.append(dict(case=name, seed=seed, fold=fold, n=len(rows),
                        **{m:score(binary, rows.target.to_numpy(), rows[m].to_numpy()) for m in methods}))
  frame[keys + methods].to_csv(out / case.name, index=False)
  return metrics


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("--base", type=Path, required=True)
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("cases", nargs="+", type=Path)
  ap.add_argument("--local", action="store_true")
  ap.add_argument("--spatial-weight", type=float, default=.5)
  args = ap.parse_args()
  if not 0 <= args.spatial_weight <= 1:
    ap.error("spatial weight must be between 0 and 1")
  args.out.mkdir(exist_ok=True, parents=True)
  scores = pd.DataFrame([r for case in args.cases for r in run(case, args.base, args.out, args.local, args.spatial_weight)])
  scores.to_csv(args.out / "scores.csv", index=False)
  print(scores.query("fold == 'all'").round(5).to_string(index=False))
