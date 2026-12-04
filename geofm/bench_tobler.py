"""Evaluate one frozen checkpoint against shared ArcGIS case CSVs (planar kilometers)."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from geofm import data
from geofm.tobler import SpatialTabICL, episode


@torch.no_grad()
def predict(model, xy, X, y, ref, query, query_x=None):
  ids = np.r_[ref, query]
  features = X[ids].copy()
  if query_x is not None:
    features[len(ref):] = query_x
  out = model(xy[ids], features, y[ref])
  pred = out.softmax(-1)[:, 1] if model.binary else out.median(dim=-1).values
  return pred.cpu().numpy()


def score(binary, truth, pred):
  if not np.isfinite(pred).all():
    raise ValueError("Nonfinite predictions")
  if binary:
    if np.any((pred < 0) | (pred > 1)):
      raise ValueError("Probability outside [0,1]")
    p = np.clip(pred.astype(float), 1e-12, 1 - 1e-12)
    return float(-np.mean(truth * np.log(p) + (1 - truth) * np.log1p(-p)))
  return float(np.abs(truth - pred).mean())


def evaluate(model, case, outdir, predict_fold=predict):
  frame = pd.read_csv(case)
  binary = model.binary
  assert frame.row.is_unique and set(frame.task) == {"binary" if binary else "continuous"}
  xy = frame[["x", "y"]].to_numpy() * 1000
  X = frame.filter(regex=r"^X\d+$").to_numpy()
  y = frame.target.to_numpy()
  pred = np.zeros(len(y))
  metrics = {}
  slopes = []
  for fold in sorted(frame.fold.unique()):
    ref, query = np.flatnonzero(frame.fold != fold), np.flatnonzero(frame.fold == fold)
    pred[query] = predict_fold(model, xy, X, y, ref, query)
    metrics[str(fold)] = score(binary, y[query], pred[query])
    if case.name.startswith("synthetic_"):
      _, beta = data.gwr_betas()
      for j in range(X.shape[1]):
        dx = np.zeros_like(X[query])
        dx[:, j] = .05
        plus = predict_fold(model, xy, X, y, ref, query, X[query] + dx)
        minus = predict_fold(model, xy, X, y, ref, query, X[query] - dx)
        truth = beta[frame.row.to_numpy()[query], j + 1]
        keep = abs(truth) > 1e-6
        slopes.extend((np.sign(plus - minus)[keep] == np.sign(truth[keep])).tolist())
  output = frame[["row", "fold"]].assign(prediction=pred, residual=y-pred)
  result = dict(case_sha256=hashlib.sha256(case.read_bytes()).hexdigest(), fold_scores=metrics,
                score=score(binary, y, pred), n=len(y))
  if slopes:
    result["slope_sign_accuracy"] = np.mean(slopes)
  outdir.mkdir(parents=True, exist_ok=True)
  output.to_csv(outdir / (case.stem + ".csv"), index=False)
  path = outdir / (case.stem + ".json")
  path.write_text(json.dumps(result, indent=2))
  print(case.stem, result["score"], flush=True)


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("--task", choices=("binary", "continuous"), required=True)
  ap.add_argument("--variant", choices=("base", "prior", "distance", "both", "ranges"), required=True)
  ap.add_argument("--checkpoints", type=Path, default=Path("ck"))
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("cases", nargs="+", type=Path)
  args = ap.parse_args()
  model = SpatialTabICL(args.task == "binary", args.variant in ("both", "distance", "ranges"), "cuda",
                       ranges_only=args.variant == "ranges")
  if args.variant != "base":
    model.restore(args.checkpoints / f"{args.task}-{args.variant}.pt")
  dest = args.out / args.variant
  for case in args.cases:
    evaluate(model, case, dest)
  xy, X, y, n = episode(54321, model.binary, 3)
  ref, query = np.arange(n), np.arange(n, len(y))
  p = predict(model, xy, X, y, ref, query)
  shuffled = predict(model, xy[np.random.default_rng(0).permutation(len(y))], X, y, ref, query)
  (dest / f"null-{args.task}.json").write_text(json.dumps(dict(mean_absolute_prediction_change=float(np.abs(p-shuffled).mean()),
      original_score=score(model.binary, y[query], p), shuffled_score=score(model.binary, y[query], shuffled)), indent=2))
