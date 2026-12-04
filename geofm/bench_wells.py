"""NorthSea well water depths: TabFM as a spatial interpolator.

python -m geofm.bench_wells --out results/<run>

Data: data/cache/northsea_wells.json (copied from spatial-stats-lab, which extracted it from
NorthSea.ddb; EPSG:3035 km). Two evaluations:
  time   - wells drilled before 2010 predict wells drilled from 2010 (the spatial-stats-lab audit split)
  block  - 5-fold spatial block CV over all wells
Sidetracks share a surface location; as in spatial-stats-lab, only the earliest well at each
location is kept, so a later sidetrack cannot sit on top of a known well.
Methods: nearest neighbor, IDW (16 neighbors, power 2), ordinary kriging (spatial-stats-lab's
`fit` / `krige`, WLS variogram, 32 neighbors; exponential and Matern 3/2), TabFM on (x, y),
TabFM on (x, y, country). All predict log depth; scores on depth (m) and on log depth.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from geofm import data
from geofm.bench import MODELS, device, estimator_factory, reg_scores

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT.parent / "spatial-stats-lab"))  # read-only reuse of its kriging
import sslab  # noqa: E402


def load_wells():
  d = json.loads((ROOT / "data" / "cache" / "northsea_wells.json").read_text())
  seen, r = set(), []
  for row in sorted(d["rows"], key=lambda row: (row[2], row[0])):  # earliest well per surface location
    if (row[3], row[4]) not in seen:
      seen.add((row[3], row[4]))
      r.append(row)
  xy = np.array([[row[3], row[4]] for row in r], float)
  uk = np.array([row[1] == "UK" for row in r], float)
  year = np.array([row[2] for row in r])
  depth = np.array([row[5] for row in r], float)
  return xy, uk, year, depth


def idw(xy_tr, y_tr, xy_te, k=16, power=2.0):
  d, i = cKDTree(xy_tr).query(xy_te, k=k)
  w = 1.0 / np.maximum(d, 1e-6) ** power
  return (w * y_tr[i]).sum(1) / w.sum(1)


def nearest(xy_tr, y_tr, xy_te):
  return y_tr[cKDTree(xy_tr).query(xy_te, k=1)[1]]


def evaluate(tr, te, xy, uk, depth, make):
  out = {}
  logd = np.log(depth)
  preds = {"nearest": nearest(xy[tr], logd[tr], xy[te]), "idw": idw(xy[tr], logd[tr], xy[te])}
  for family in ("exponential", "matern32"):
    a, nu, _ = sslab.fit(xy[tr], logd[tr], family, "wls", "fitted", 0, 0)
    preds[f"kriging_{family}"] = sslab.krige(xy[tr], logd[tr], xy[te], family, a, nu, 0, 32)[0]
  for name, Z in (("tabfm_xy", xy), ("tabfm_xy_country", np.column_stack([xy, uk]))):
    est = make().fit(Z[tr], logd[tr].astype(np.float32))
    preds[name] = np.asarray(est.predict(Z[te]), float)
  for name, p in preds.items():  # all methods predict log depth; score on both scales
    out[name] = {"log": reg_scores(logd[te], p), "depth": reg_scores(depth[te], np.exp(p))}
  return out


def main(argv=None):
  ap = argparse.ArgumentParser()
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--n-estimators", type=int, default=4)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--model", choices=MODELS, default="tabfm", help="tabular backend (method keys keep the tabfm_ names)")
  args = ap.parse_args(argv)
  args.out.mkdir(parents=True, exist_ok=True)
  xy, uk, year, depth = load_wells()
  make = estimator_factory(args.model, "regression", args.n_estimators)
  res = {"device": device(), "n": len(depth), "args": {k: str(v) for k, v in vars(args).items()},
         "sources": data.source_hashes()}
  t0 = time.time()
  res["time"] = evaluate(year < 2010, year >= 2010, xy, uk, depth, make)
  res["time"]["sizes"] = {"train": int((year < 2010).sum()), "test": int((year >= 2010).sum())}
  print("time split", f"{time.time() - t0:.0f}s", flush=True)
  folds = data.block_folds(xy, seed=args.seed)
  per = [evaluate(folds != f, folds == f, xy, uk, depth, make) for f in range(folds.max() + 1)]
  res["block"] = {m: {s: {k: float(np.mean([p[m][s][k] for p in per])) for k in per[0][m][s]} for s in per[0][m]} for m in per[0]}
  print("block cv", f"{time.time() - t0:.0f}s", flush=True)
  (args.out / "metrics.json").write_text(json.dumps(res, indent=2))
  print(json.dumps({e: {m: v["depth"] for m, v in res[e].items() if m != "sizes"} for e in ("time", "block")}, indent=1))


if __name__ == "__main__":
  main()
