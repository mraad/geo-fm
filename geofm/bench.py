"""Phase 1 benchmark: GW-TabFM against GWR, global TabFM and global linear models.

python -m geofm.bench --out results/<run> [--quick]

Spatial block CV (5 folds) for out-of-sample scores; in-sample local coefficients
on the full grid against the true surfaces. Writes metrics.json with source SHA-256.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from sklearn.linear_model import LinearRegression, LogisticRegression, PoissonRegressor
from sklearn.metrics import accuracy_score, f1_score, log_loss, mean_poisson_deviance

from geofm import data, gwfm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT.parent / "gwr-cuda"))  # read-only reuse; gwr-cuda has no package metadata
from gwr_cuda import gwr as gwr_tool  # noqa: E402


def device():
  import torch
  return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def load_tabfm(kind: str):
  from tabfm import tabfm_v1_0_0_pytorch as T
  return T.load(model_type=kind).to(device())


MODELS = ("tabfm", "tabicl", "mitra", "mitra_ft")


def estimator_factory(name: str, kind: str, n_estimators: int = 4):
  """make() -> a fresh sklearn estimator. kind: "classification" | "regression".
  Weights: tabfm non-commercial; tabicl (TabICLv2) BSD-3; mitra Apache-2.0.
  mitra is zero-shot; mitra_ft keeps AutoGluon's default of 50 fine-tuning steps on every fit."""
  clf = kind == "classification"
  if name == "tabfm":
    from tabfm import TabFMClassifier, TabFMRegressor
    model, Est = load_tabfm(kind), (TabFMClassifier if clf else TabFMRegressor)
    return lambda: Est(model=model, n_estimators=n_estimators)
  if name == "tabicl":
    from tabicl import TabICLClassifier, TabICLRegressor
    Est = TabICLClassifier if clf else TabICLRegressor
    return lambda: Est(n_estimators=n_estimators, device=device())
  if name in ("mitra", "mitra_ft"):
    from autogluon.tabular.models.mitra.sklearn_interface import MitraClassifier, MitraRegressor
    Est = MitraClassifier if clf else MitraRegressor
    ft = name == "mitra_ft"
    return lambda: Est(n_estimators=n_estimators, device=device(), verbose=False, fine_tune=ft)
  raise ValueError(f"unknown model {name!r}; choose from {MODELS}")


# ---------- GWR baseline (bandwidth from gwr-cuda AICc golden search, then local fits at new points)


def gwr_bandwidth(xy, X, y, model_type):
  out = gwr_tool.gwr(xy, X, y, "NUMBER_OF_NEIGHBORS", "GOLDEN_SEARCH", scale=False, model_type=model_type)
  return int(out["diagnostics"]["Number of Neighbors"]), out


def gwr_predict(xy_tr, X_tr, y_tr, xy_te, X_te, k, binary, count=False):
  """Adaptive bisquare local fit at each new point, Esri's weighting (distance / distance to k-th)."""
  d, idx = cKDTree(xy_tr).query(xy_te, k=k)
  out = []
  for di, ii, x in zip(d, idx, X_te):
    w = gwfm.bisquare(di, di[-1]) + 1e-12
    if binary:
      yy = y_tr[ii]
      if len(np.unique(yy)) == 1:
        out.append(float(yy[0]) * (1 - 2e-3) + 1e-3)
        continue
      m = LogisticRegression(C=1e6, max_iter=1000).fit(X_tr[ii], yy, sample_weight=w)
      out.append(m.predict_proba(x[None])[0, 1])
    elif count:  # Poisson GWR (arcpy COUNT); unpenalized, as R's glm
      m = PoissonRegressor(alpha=0, max_iter=1000).fit(X_tr[ii], y_tr[ii], sample_weight=w)
      out.append(m.predict(x[None])[0])
    else:
      m = LinearRegression().fit(X_tr[ii], y_tr[ii], sample_weight=w)
      out.append(m.predict(x[None])[0])
  return np.array(out)


# ---------- scoring


def reg_scores(y, p):
  ss = ((y - y.mean()) ** 2).sum()
  return {"rmse": float(np.sqrt(np.mean((y - p) ** 2))), "r2": float(1 - ((y - p) ** 2).sum() / ss)}


def count_scores(y, p):
  return {**reg_scores(y, p), "poisson_deviance": float(mean_poisson_deviance(y, np.clip(p, 1e-6, None)))}


def clf_scores(y, p1):
  p1 = np.clip(p1, 1e-3, 1 - 1e-3)
  return {"log_loss": float(log_loss(y, p1, labels=[0, 1])), "accuracy": float(accuracy_score(y, p1 > 0.5)),
          "macro_f1": float(f1_score(y, p1 > 0.5, average="macro")), "brier": float(np.mean((p1 - y) ** 2))}


def coef_rmse(fields, B, names):
  return {n: float(np.sqrt(np.mean((fields[n] - B[:, j]) ** 2))) for j, n in enumerate(names)}


# ---------- runs


def run_task(task, args, make, log):
  binary = task == "binary"
  if args.dataset == "georgia":
    xy, X, y, B = data.georgia(binary=binary)
  else:
    xy, X, y, B = (data.gw_logistic_grid if binary else data.gwr_grid)(n=args.n, seed=args.seed)
  names = ["INTRCPT"] + [f"C_X{j + 1}" for j in range(X.shape[1])]
  folds = data.block_folds(xy, seed=args.seed)
  GW, mt = (gwfm.GWClassifier, "BINARY") if binary else (gwfm.GWRegressor, "CONTINUOUS")

  local = not args.no_local
  methods = ("global_linear", "gwr", "tabfm_global_xy") + (("gw_tabfm",) if local else ())
  preds = {m: np.zeros(len(y)) for m in methods}
  ks = {"gwr": [], "gw_tabfm": []}
  for f in range(folds.max() + 1):
    tr, te = folds != f, folds == f
    t0 = time.time()
    lin = LogisticRegression(C=1e6, max_iter=1000) if binary else LinearRegression()
    lin.fit(X[tr], y[tr])
    preds["global_linear"][te] = lin.predict_proba(X[te])[:, 1] if binary else lin.predict(X[te])

    k_gwr, _ = gwr_bandwidth(xy[tr], X[tr], y[tr], mt)
    ks["gwr"].append(k_gwr)
    preds["gwr"][te] = gwr_predict(xy[tr], X[tr], y[tr], xy[te], X[te], k_gwr, binary)

    g = make().fit(np.hstack([xy[tr], X[tr]]), y[tr].astype(np.float32) if not binary else y[tr])
    Z = np.hstack([xy[te], X[te]])
    preds["tabfm_global_xy"][te] = g.predict_proba(Z)[:, 1] if binary else g.predict(Z)

    if local:
      gw = GW(make, k=50).fit(xy[tr], X[tr], y[tr])
      sub = np.random.default_rng(args.seed + f).choice(tr.sum(), size=min(args.cv_points, tr.sum()), replace=False)
      k, _ = gwfm.select_k(gw, args.k_lo, args.k_hi, idx=sub, tol=args.k_tol)
      ks["gw_tabfm"].append(k)
      preds["gw_tabfm"][te] = gw.predict_proba(xy[te], X[te])[:, 1] if binary else gw.predict(xy[te], X[te])
    log(f"{task} fold {f}: k_gwr={k_gwr} k_gw_tabfm={ks['gw_tabfm'][-1] if local else '-'} {time.time() - t0:.0f}s")

  score = clf_scores if binary else reg_scores
  out = {"oos": {m: score(y, p) for m, p in preds.items()}, "k": ks}

  # In-sample local coefficients on all rows: against truth when known, always against GWR.
  k_full, g_out = gwr_bandwidth(xy, X, y, mt)
  G = np.column_stack([g_out["fields"][n] for n in names])
  coefs = {"global_gw_tabfm": global_fields(make, xy, X, y, binary)}
  if local:
    gw = GW(make, k=int(np.median(ks["gw_tabfm"]))).fit(xy, X, y)
    coefs["gw_tabfm"] = coef_fields(gw, xy, X, binary)
  out["k_full"] = {"gwr": k_full}
  if B is not None:
    out["coef_rmse"] = {"gwr": coef_rmse(g_out["fields"], B, names), **{m: coef_rmse(c, B, names) for m, c in coefs.items()}}
  out["coef_corr_with_gwr"] = {m: {n: float(np.corrcoef(c[n], G[:, j])[0, 1]) for j, n in enumerate(names)}
                               for m, c in coefs.items()}
  np.savez_compressed(args.out / f"{task}_coefficients.npz", xy=xy, gwr=G,
                      **{m: np.column_stack([c[n] for n in names]) for m, c in coefs.items()},
                      **({} if B is None else {"true": B}))
  return out


def coef_fields(gw, xy, X, binary):
  """Local coefficients of a fitted GW model (class-1 logit for binary), keyed like arcpy.stats.GWR fields."""
  _, beta, icpt = gw.local_fit(xy, X)
  if binary:
    beta, icpt = beta[:, :, 1], icpt[:, 1]
  return {"INTRCPT": icpt, **{f"C_X{j + 1}": beta[:, j] for j in range(X.shape[1])}}


def global_fields(make, xy, X, y, binary):
  return coef_fields(gwfm.GlobalGW(make).fit(xy, X, y), xy, X, binary)


def global_coef_report(out_dir: Path, n_estimators: int = 4, model_name: str = "tabfm"):
  """Coefficient recovery of GlobalGW on all four cases (fast; no CV)."""
  res = {}
  for task in ("continuous", "binary"):
    binary = task == "binary"
    make = estimator_factory(model_name, "classification" if binary else "regression", n_estimators)
    for dataset in ("synthetic", "georgia"):
      if dataset == "georgia":
        xy, X, y, B = data.georgia(binary=binary)
      else:
        xy, X, y, B = (data.gw_logistic_grid if binary else data.gwr_grid)(n=25, seed=0)
      names = ["INTRCPT"] + [f"C_X{j + 1}" for j in range(X.shape[1])]
      _, g = gwr_bandwidth(xy, X, y, "BINARY" if binary else "CONTINUOUS")
      G = np.column_stack([g["fields"][n] for n in names])
      f = global_fields(make, xy, X, y, binary)
      r = {"corr_with_gwr": {n: float(np.corrcoef(f[n], G[:, j])[0, 1]) for j, n in enumerate(names)}}
      if B is not None:
        r["coef_rmse"] = {"global_gw_tabfm": coef_rmse(f, B, names), "gwr": coef_rmse(g["fields"], B, names)}
      res[f"{dataset}_{task}"] = r
      np.savez_compressed(out_dir / f"{dataset}_{task}_global_coefficients.npz", xy=xy, gwr=G,
                          global_gw_tabfm=np.column_stack([f[n] for n in names]), **({} if B is None else {"true": B}))
    del make
  return res


def main(argv=None):
  ap = argparse.ArgumentParser()
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--n", type=int, default=25)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--n-estimators", type=int, default=4)
  ap.add_argument("--cv-points", type=int, default=60)
  ap.add_argument("--k-lo", type=int, default=20)
  ap.add_argument("--k-hi", type=int, default=200)
  ap.add_argument("--k-tol", type=int, default=10)
  ap.add_argument("--tasks", default="continuous,binary")
  ap.add_argument("--dataset", choices=["synthetic", "georgia"], default="synthetic")
  ap.add_argument("--global-coef-only", action="store_true", help="only GlobalGW coefficient recovery, all cases")
  ap.add_argument("--no-local", action="store_true", help="skip per-location GW-TabFM (slow)")
  ap.add_argument("--model", choices=MODELS, default="tabfm", help="tabular backend (method keys keep the tabfm_ names)")
  ap.add_argument("--write-arcpy-cases", action="store_true", help="write <dataset>_<task>_s<seed>.csv for arcpy/ to --out and exit")
  args = ap.parse_args(argv)
  args.out.mkdir(parents=True, exist_ok=True)
  if args.write_arcpy_cases:
    for task in args.tasks.split(","):
      write_arcpy_case(args.dataset, task, args.seed, args.out / f"{args.dataset}_{task}_s{args.seed}.csv")
    return
  if args.global_coef_only:
    res = global_coef_report(args.out, args.n_estimators, args.model)
    res["sources"] = data.source_hashes()
    (args.out / "metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))
    return
  logf = open(args.out / "log.txt", "w")

  def log(msg):
    print(msg, flush=True)
    logf.write(msg + "\n")
    logf.flush()

  res = {"args": {k: str(v) for k, v in vars(args).items()}, "device": device(),
         "sources": data.source_hashes()}
  for task in args.tasks.split(","):
    make = estimator_factory(args.model, "classification" if task == "binary" else "regression", args.n_estimators)
    res[task] = run_task(task, args, make, log)
    del make
    (args.out / "metrics.json").write_text(json.dumps(res, indent=2))
  log(json.dumps({t: res[t]["oos"] for t in args.tasks.split(",")}, indent=1))


def load_case(dataset: str, task: str, seed: int = 0):
  """(xy, X, y, B, folds) exactly as run_task builds them."""
  binary = task == "binary"
  if dataset in data.REAL:
    xy, X, y, native, _ = data.real(dataset)
    if task != native:
      raise ValueError(f"{dataset} is a {native} dataset, not {task}")
    B = None
  elif dataset == "georgia":
    xy, X, y, B = data.georgia(binary=binary)
  else:
    xy, X, y, B = (data.gw_logistic_grid if binary else data.gwr_grid)(n=25, seed=seed)
  return xy, X, y, B, data.block_folds(xy, seed=seed)


def write_arcpy_case(dataset: str, task: str, seed: int, path: Path, emb: str | None = None):
  """CSV for arcpy/run_forest.py and arcpy/run_gwr.py: row, x, y, X1..Xp, target, fold, task.
  emb: append data.location_embedding columns after the covariates (case name <dataset>-<emb>)."""
  import pandas as pd

  xy, X, y, _, folds = load_case(dataset, task, seed)
  if emb:  # z-scored: arcpy Forest rejects tiny-valued fields (ERROR 110180); predictions do not change
    E = data.location_embedding(dataset, emb)
    X = np.hstack([X, (E - E.mean(0)) / (E.std(0) + 1e-12)])
  df = pd.DataFrame({"row": np.arange(len(y)), "x": xy[:, 0], "y": xy[:, 1],
                     **{f"X{j + 1}": X[:, j] for j in range(X.shape[1])}, "target": y, "fold": folds, "task": task})
  df.to_csv(path, index=False)


def arcpy_case_dir(tool: str, case: str, seed: int = 0) -> Path:
  return ROOT / "results" / "arcpy" / (f"{tool}_{case}" + (f"_s{seed}" if seed else ""))


def forest_scores(case: str, seed: int = 0):
  """Score saved arcpy predictions for one case and seed (results/arcpy/{forest,gwr}_<case>[_s<seed>]/)
  like the other methods. Keys: arcpy_forest_based, arcpy_gradient_boosted, arcpy_gwr (when present)."""
  import pandas as pd

  dataset, task = case.rsplit("_", 1)
  binary = task == "binary"
  y = load_case(dataset.split("-")[0], task, seed)[2]  # "<dataset>-<emb>" cases share the target
  out = {}
  for tool in ("forest", "gwr"):
    f = arcpy_case_dir(tool, case, seed) / "predictions.csv"
    if not f.exists():
      continue
    for model, g in pd.read_csv(f).groupby("model"):
      g = g.sort_values("row")
      if len(g) != len(y) or (g.row.to_numpy() != np.arange(len(y))).any():
        raise ValueError(f"{case} s{seed} {model}: predictions do not cover every row once")
      key = "arcpy_" + model.lower().replace("-", "_")
      out[key] = (clf_scores(y, g.prob_1.to_numpy(float)) if binary else
                  (count_scores if task == "count" else reg_scores)(y, g.predicted.to_numpy(float)))
  return out


if __name__ == "__main__":
  main()
