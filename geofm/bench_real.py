"""Phase 5 step 2: every method on the real datasets (data.REAL), in each one's native task.

python -m geofm.bench_real --group baselines --out results/p5-real-baselines   # global GLM + GWR refit (gwr-cuda)
python -m geofm.bench_real --group tabicl   --out results/p5-real-tabicl      # one global model on x, y, X
python -m geofm.bench_real --group tabicl --rate --datasets tokyo --out results/p5-real-tabicl-rate  # count / exposure
python -m geofm.bench_real --group tabicl --emb pdfm_lite --out results/p5-real-tabicl-pdfm_lite  # + location embedding
python -m geofm.bench_real --write-arcpy-cases --out results/arcpy_cases        # cases for arcpy/run_all.py

Same spatial block folds as Phase 1 (data.block_folds, 5 blocks, per seed). Writes <out>/<dataset>_s<seed>.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression, PoissonRegressor

from geofm import data
from geofm.bench import (MODELS, gwr_tool, clf_scores, count_scores, estimator_factory, gwr_bandwidth, gwr_predict, load_case,
                         reg_scores, write_arcpy_case)

SCORE = {"continuous": reg_scores, "binary": clf_scores, "count": count_scores}
GWR_TYPE = {"continuous": "CONTINUOUS", "binary": "BINARY", "count": "COUNT"}


def gwr_bandwidth_retry(xy, X, y, model_type):
  """gwr-cuda golden search; on a singular local fit, double its lower bound (30, 60, ... 480), as
  arcpy/run_gwr.py does after ERROR 110222. Returns (neighbors, lower bound used)."""
  default = gwr_tool.MIN_NEIGHBORS
  try:
    for lo in (default, 60, 120, 240, 480):
      gwr_tool.MIN_NEIGHBORS = lo  # module constant; gwr-cuda has no argument for it
      try:
        return gwr_bandwidth(xy, X, y, model_type)[0], lo
      except np.linalg.LinAlgError:
        if lo == 480:
          raise
  finally:
    gwr_tool.MIN_NEIGHBORS = default


def _linear(binary, count):
  return (LogisticRegression(C=1e6, max_iter=5000) if binary else
          PoissonRegressor(alpha=0, max_iter=5000) if count else LinearRegression())


def run(dataset, seed, group, make=None, log=print, rate=False, emb=None):
  """rate=True (count sets): the model predicts y / exposure (exposure = exp of data.REAL_EXPOSURE column),
  then multiplies back. Exposure stays a feature too."""
  task = data.REAL[dataset]
  xy, X, y, _, folds = load_case(dataset, task, seed)
  E = data.location_embedding(dataset, emb) if emb else np.empty((len(y), 0))
  if rate:
    feats = data.real(dataset)[4]
    expo = np.exp(X[:, feats.index(data.REAL_EXPOSURE[dataset])])
  binary, count = task == "binary", task == "count"
  preds, ks, mins, secs = {}, [], [], {}
  for f in range(folds.max() + 1):
    tr, te = folds != f, folds == f
    t0 = time.time()
    if group == "baselines" and emb:  # same extra columns for the global model; GWR runs in arcpy (outpc5)
      lin = _linear(binary, count)
      XE = np.hstack([X, E])
      mu, sd = XE[tr].mean(0), XE[tr].std(0) + 1e-12  # scale for the unpenalized solvers
      lin.fit((XE[tr] - mu) / sd, y[tr])
      Zs = (XE[te] - mu) / sd
      preds.setdefault(f"global_linear_{emb}", np.zeros(len(y)))[te] = lin.predict_proba(Zs)[:, 1] if binary else lin.predict(Zs)
      if "gwr_failed" not in secs:  # gwr-cuda with the same columns as arcpy's <dataset>-<emb> case
        try:
          k, lo = gwr_bandwidth_retry(xy[tr], XE[tr], y[tr], GWR_TYPE[task])
          ks.append(k)
          mins.append(lo)
          preds.setdefault(f"gwr_{emb}", np.zeros(len(y)))[te] = gwr_predict(xy[tr], XE[tr], y[tr], xy[te], XE[te], k, binary, count)
        except np.linalg.LinAlgError as e:  # still singular at 480 neighbors: record, keep the GLM result
          secs["gwr_failed"] = f"fold {f}: {e}"  # its partial predictions are dropped after the loop
    elif group == "baselines":
      lin = _linear(binary, count)
      lin.fit(X[tr], y[tr])
      preds.setdefault("global_linear", np.zeros(len(y)))[te] = lin.predict_proba(X[te])[:, 1] if binary else lin.predict(X[te])
      k, lo = gwr_bandwidth_retry(xy[tr], X[tr], y[tr], GWR_TYPE[task])
      ks.append(k)
      mins.append(lo)
      preds.setdefault("gwr", np.zeros(len(y)))[te] = gwr_predict(xy[tr], X[tr], y[tr], xy[te], X[te], k, binary, count)
    else:  # method key keeps the tabfm_ name used in Phase 1
      target = y[tr] / expo[tr] if rate else y[tr]
      g = make().fit(np.hstack([xy[tr], X[tr], E[tr]]), target.astype(int) if binary else target.astype(np.float32))
      Z = np.hstack([xy[te], X[te], E[te]])
      p = g.predict_proba(Z)[:, 1] if binary else g.predict(Z)
      if rate:
        p = np.maximum(p, 1e-6) * expo[te]  # a regressor can go below 0; Poisson deviance needs > 0
      preds.setdefault("tabfm_rate_xy" if rate else f"tabfm_{emb}_xy" if emb else "tabfm_global_xy", np.zeros(len(y)))[te] = p
    secs[f] = round(time.time() - t0, 1)
    log(f"{dataset} s{seed} {group} fold {f}: {secs[f]}s" + (f" k={ks[-1]}" if ks else ""))
  if "gwr_failed" in secs:
    preds.pop(f"gwr_{emb}", None)
  return {"dataset": dataset, "task": task, "seed": seed, "n": len(y), "p": X.shape[1],
          "oos": {m: SCORE[task](y, p) for m, p in preds.items()}, "k_gwr": ks, "gwr_min_neighbors": mins, "fold_seconds": secs}


def main(argv=None):
  ap = argparse.ArgumentParser()
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--group", choices=("baselines",) + MODELS, default="baselines")
  ap.add_argument("--datasets", default=",".join(data.REAL))
  ap.add_argument("--seeds", default="0,1,2,3,4")
  ap.add_argument("--n-estimators", type=int, default=4)
  ap.add_argument("--write-arcpy-cases", action="store_true")
  ap.add_argument("--emb", choices=data.LOCATION_EMBEDDINGS, help="add location embedding columns (data.location_embedding)")
  ap.add_argument("--rate", action="store_true", help="count sets: predict y / exposure, then multiply back")
  args = ap.parse_args(argv)
  args.out.mkdir(parents=True, exist_ok=True)
  names, seeds = args.datasets.split(","), [int(s) for s in args.seeds.split(",")]
  if args.write_arcpy_cases:
    for d in names:
      for s in seeds:
        tag = f"{d}-{args.emb}" if args.emb else d
        write_arcpy_case(d, data.REAL[d], s, args.out / f"{tag}_{data.REAL[d]}_s{s}.csv", emb=args.emb)
    return
  makers = {}
  for d in names:
    kind = "classification" if data.REAL[d] == "binary" else "regression"
    if args.group != "baselines" and kind not in makers:
      makers[kind] = estimator_factory(args.group, kind, args.n_estimators)
    for s in seeds:
      path = args.out / f"{d}_s{s}.json"
      if path.exists():
        continue
      if args.rate and d not in data.REAL_EXPOSURE:
        raise SystemExit(f"--rate needs an exposure column; {d} has none (data.REAL_EXPOSURE)")
      r = run(d, s, args.group, makers.get(kind), rate=args.rate, emb=args.emb)
      path.write_text(json.dumps(r, indent=1))
      print(json.dumps({d: r["oos"]}), flush=True)


if __name__ == "__main__":
  main()
