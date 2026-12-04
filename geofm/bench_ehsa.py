"""Phase 2 benchmark: forecast Emerging Hot Spot categories on the Chicago burglary cube.

python -m geofm.bench_ehsa --out results/<run> [--origins 4] [--h 6] [--window 36] [--distance 3]

Rolling origins: for origin o the cube is cut after its last h * o steps are dropped,
then the last h steps of the cut cube are held out.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from geofm import data, forecast_ehsa as fe



def main(argv=None):
  ap = argparse.ArgumentParser()
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--origins", type=int, default=4)
  ap.add_argument("--crime", choices=data.CHICAGO_CRIMES, default="burglary")
  ap.add_argument("--h", type=int, default=6)
  ap.add_argument("--window", type=int, default=36)
  ap.add_argument("--distance", type=float, default=3.0)
  ap.add_argument("--samples", type=int, default=100)
  ap.add_argument("--lam", type=float, default=0.5)
  ap.add_argument("--device", default=None)
  ap.add_argument("--direct", action="store_true", help="also run the GW-TabFM direct classification route")
  ap.add_argument("--k", type=int, default=150, help="neighbors (rows) for the direct route")
  ap.add_argument("--forecaster", choices=list(fe.FORECASTERS), default="timesfm3",
                  help="method keys keep the timesfm_ names")
  ap.add_argument("--model", default="tabfm", help="tabular backend for --direct (tabfm, tabicl, mitra, mitra_ft)")
  args = ap.parse_args(argv)
  args.out.mkdir(parents=True, exist_ok=True)

  xy, cube, beats, months = data.chicago_cube(crime=args.crime)
  need = args.window + args.h + args.h * (args.origins - 1)
  if cube.shape[1] < need:
    raise SystemExit(f"{args.origins} origins need {need} months; the cube has {cube.shape[1]}")
  f = fe.FORECASTERS[args.forecaster](args.device)
  if args.direct:
    from geofm import gwfm
    from geofm.bench import estimator_factory
    make = estimator_factory(args.model, "classification", 4)
    gw_factory = lambda: gwfm.GWClassifier(make, k=args.k, kernel="BOX")
  runs = []
  for o in range(args.origins):
    c = cube[:, : cube.shape[1] - args.h * o] if o else cube
    t0 = time.time()
    res, extras = fe.backtest(xy, c, args.h, f, args.distance, 1, args.samples, season=12, lam=args.lam,
                              window=args.window)
    if args.direct:
      res["gw_tabfm_direct"], _ = fe.direct_backtest(xy, c, args.h, gw_factory, args.distance, args.window)
    mae = {k: v for k, v in extras.items() if k.endswith("_mae")}
    runs.append({"last_month": months[c.shape[1] - 1], "scores": res, "mae": mae})
    np.savez_compressed(args.out / f"origin{o}.npz", truth=extras["truth"],
                        **{k: v for k, v in extras.items() if k.endswith("_probs")})
    print(o, months[c.shape[1] - 1], f"{time.time() - t0:.0f}s", json.dumps({m: s["accuracy"] for m, s in res.items()}), flush=True)

  methods = runs[0]["scores"].keys()
  mean = {m: {k: float(np.mean([r["scores"][m][k] for r in runs])) for k in runs[0]["scores"][m]} for m in methods}
  out = {"args": {k: str(v) for k, v in vars(args).items()}, "locations": len(beats), "mean": mean, "runs": runs,
         "sources": data.source_hashes()}
  (args.out / "metrics.json").write_text(json.dumps(out, indent=2))
  print(json.dumps(mean, indent=1))


if __name__ == "__main__":
  main()
